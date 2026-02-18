#!/usr/bin/env python3
# compute_narrative_metrics.py
#
# Document-level narrative drift + cross-company distance (NO BOOTSTRAP)
# Metrics: BERTScore-F1 (symmetric), ROUGE-L-F1 (symmetric), JSD (unigram, symmetric)
#
# Example:
#   CUDA_VISIBLE_DEVICES=1 python3 /home/gperalta/10-k_nvda_amd_2016_2025/compute_narrative_metrics.py \
#     --in_dir /home/gperalta/10-k_nvda_amd_2016_2025/txt_clean \
#     --out_csv /home/gperalta/10-k_nvda_amd_2016_2025/narrative_metrics_results.csv \
#     --years 2016 2025 \
#     --device cuda
#
# Dependencies:
#   pip install -U bert-score numpy tqdm
#
# Notes:
# - BERTScore is computed symmetrically: 0.5*(score(A,B)+score(B,A))
# - ROUGE-L-F1 computed symmetrically as well
# - JSD is symmetric by construction

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List, Tuple, Callable

import numpy as np
from tqdm import tqdm

# ---------------------------
# ROUGE-L (F1) implementation
# ---------------------------

def _lcs_len(x: List[str], y: List[str]) -> int:
    n, m = len(x), len(y)
    if n == 0 or m == 0:
        return 0

    prev = [0] * (m + 1)
    curr = [0] * (m + 1)

    for i in range(1, n + 1):
        xi = x[i - 1]
        for j in range(1, m + 1):
            if xi == y[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = curr[j - 1] if curr[j - 1] >= prev[j] else prev[j]
        prev, curr = curr, prev

    return prev[m]

_word_re = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")

def _word_tokens(s: str) -> List[str]:
    return _word_re.findall(s.lower())

def rouge_l_f1(A: str, B: str, max_tokens: int = 6000) -> float:
    ta = _word_tokens(A)
    tb = _word_tokens(B)

    if max_tokens is not None:
        ta = ta[:max_tokens]
        tb = tb[:max_tokens]

    if not ta or not tb:
        return 0.0

    lcs = _lcs_len(ta, tb)
    prec = lcs / max(1, len(ta))
    rec = lcs / max(1, len(tb))
    if prec + rec == 0:
        return 0.0
    return (2 * prec * rec) / (prec + rec)

def rouge_l_f1_sym(A: str, B: str, max_tokens: int = 6000) -> float:
    return 0.5 * (rouge_l_f1(A, B, max_tokens=max_tokens) + rouge_l_f1(B, A, max_tokens=max_tokens))

# ---------------------------
# JSD unigram
# ---------------------------

def tokenize_for_jsd(text: str) -> List[str]:
    return _word_tokens(text)

def jsd_unigram(A: str, B: str, eps: float = 1e-8, max_vocab: int = 200000) -> float:
    tokA = tokenize_for_jsd(A)
    tokB = tokenize_for_jsd(B)
    if not tokA or not tokB:
        return 0.0

    from collections import Counter
    cA = Counter(tokA)
    cB = Counter(tokB)

    vocab = list((cA.keys() | cB.keys()))
    if len(vocab) > max_vocab:
        cAll = cA + cB
        vocab = [w for w, _ in cAll.most_common(max_vocab)]

    V = len(vocab)
    totalA = sum(cA[w] for w in vocab)
    totalB = sum(cB[w] for w in vocab)

    denomA = totalA + eps * V
    denomB = totalB + eps * V

    p = np.empty(V, dtype=np.float64)
    q = np.empty(V, dtype=np.float64)

    for i, w in enumerate(vocab):
        p[i] = (cA.get(w, 0) + eps) / denomA
        q[i] = (cB.get(w, 0) + eps) / denomB

    m = 0.5 * (p + q)

    kl_pm = np.sum(p * np.log(p / m))
    kl_qm = np.sum(q * np.log(q / m))
    jsd = 0.5 * (kl_pm + kl_qm)
    return float(jsd)

# ---------------------------
# BERTScore (sym)
# ---------------------------

def bertscore_f1_sym(A: str, B: str, model_type: str, device: str, batch_size: int = 8) -> float:
    """
    Symmetric BERTScore F1:
      0.5*(BERTScore_F1(A,B) + BERTScore_F1(B,A))
    Uses bert-score library.
    """
    try:
        from bert_score import score as bert_score  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "Missing dependency bert-score. Install with: pip install -U bert-score"
        ) from e

    # A -> B
    _, _, F1 = bert_score([A], [B], model_type=model_type, device=device, batch_size=batch_size, verbose=False)
    f_ab = float(F1[0].cpu().numpy())

    # B -> A
    _, _, F1 = bert_score([B], [A], model_type=model_type, device=device, batch_size=batch_size, verbose=False)
    f_ba = float(F1[0].cpu().numpy())

    return 0.5 * (f_ab + f_ba)

# ---------------------------
# IO helpers
# ---------------------------

def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").strip()

def load_docs(in_dir: Path, years: List[int]) -> Dict[Tuple[str, int], str]:
    docs: Dict[Tuple[str, int], str] = {}
    for c in ["amd", "nvda"]:
        for y in years:
            p = in_dir / f"{c}_{y}.txt"
            if not p.exists():
                raise FileNotFoundError(f"Missing file: {p}")
            docs[(c, y)] = read_text(p)
    return docs

# ---------------------------
# Main
# ---------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", type=str, required=True, help="Folder with amd_YYYY.txt and nvda_YYYY.txt")
    ap.add_argument("--out_csv", type=str, required=True, help="Output CSV path")
    ap.add_argument("--years", type=int, nargs=2, default=[2016, 2025], help="StartYear EndYear inclusive")
    ap.add_argument("--device", type=str, default="cpu", help="cpu | cuda | cuda:0 ...")
    ap.add_argument("--bertscore_model", type=str, default="roberta-large", help="bert-score model_type (English)")
    ap.add_argument("--bertscore_batch", type=int, default=8, help="bert-score batch size")
    ap.add_argument("--rouge_max_tokens", type=int, default=6000, help="Cap tokens for ROUGE-L speed")
    ap.add_argument("--eps", type=float, default=1e-8, help="Smoothing for JSD")
    args = ap.parse_args()

    in_dir = Path(args.in_dir).expanduser().resolve()
    out_csv = Path(args.out_csv).expanduser().resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    y0, y1 = args.years
    years = list(range(y0, y1 + 1))

    print(f"[INFO] in_dir: {in_dir}")
    print(f"[INFO] years: {years[0]}..{years[-1]}")
    print(f"[INFO] device: {args.device}")
    print(f"[INFO] bertscore_model: {args.bertscore_model}")

    docs = load_docs(in_dir, years)

    # Metric functions
    def rouge_sym(A: str, B: str) -> float:
        return rouge_l_f1_sym(A, B, max_tokens=args.rouge_max_tokens)

    def jsd_fn(A: str, B: str) -> float:
        return jsd_unigram(A, B, eps=args.eps)

    def bert_fn(A: str, B: str) -> float:
        return bertscore_f1_sym(A, B, model_type=args.bertscore_model, device=args.device, batch_size=args.bertscore_batch)

    metric_map: Dict[str, Callable[[str, str], float]] = {
        "bertscore_f1_sym": bert_fn,
        "rougeL_f1_sym": rouge_sym,
        "jsd_unigram": jsd_fn,
    }

    rows = []
    tasks = []

    # Temporal drift (2017..y1)
    for company in ["amd", "nvda"]:
        for y in years[1:]:
            tasks.append(("temporal", company, y, y - 1))

    # Cross-company (all years)
    for y in years:
        tasks.append(("cross_company", "amd_vs_nvda", y, y))

    # Run tasks (document-level only)
    for kind, label, y, yref in tqdm(tasks, desc="Computing metrics"):
        if kind == "temporal":
            A = docs[(label, y)]
            B = docs[(label, yref)]
            meta = {"task": kind, "company": label, "year": y, "ref_year": yref}
        else:
            A = docs[("amd", y)]
            B = docs[("nvda", y)]
            meta = {"task": kind, "company": "amd_vs_nvda", "year": y, "ref_year": y}

        for metric_name, fn in metric_map.items():
            point = fn(A, B)
            rows.append({
                **meta,
                "metric": metric_name,
                "estimate": point,
            })

    # Write CSV (no CI columns)
    fieldnames = ["task", "company", "year", "ref_year", "metric", "estimate"]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"[DONE] Wrote: {out_csv}")
    print("[NOTE] Document-level only. BERTScore/ROUGE symmetric; JSD symmetric by definition.")

if __name__ == "__main__":
    main()