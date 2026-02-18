#!/usr/bin/env python3
# clean_txt.py
# Sanitiza textos OCR/HTML->TXT para análisis NLP posterior (10-K NVDA/AMD).
#
# Limpia:
# - Ruido del visor/export: timestamps, doc-id, fracción página (6/116)
# - Ruido típico SEC: "Document", URLs sec.gov/Archives, filenames .htm/.html
# - (Conservador) números sueltos SOLO si son claramente artefacto (no borra edades/valores importantes)
# - Opcional: Table of Contents
# - Opcional: headers/footers repetidos por fingerprint
#
# Uso:
#   uv run python clean_txt.py /home/gperalta/10-k_nvda_amd_2016_2025/txt --out /home/gperalta/10-k_nvda_amd_2016_2025/txt_clean
#
# Opcional:
#   uv run python clean_txt.py ... --rm_headers_footers --min_line_len 20 --min_repeat 3
#
# Compatible con Python 3.8+. Sin sudo.

import argparse
import hashlib
import re
import sys
import unicodedata
from pathlib import Path
from typing import List, Tuple, Dict

# -------------------------
# Normalizaciones básicas
# -------------------------

BOM = "\ufeff"

RE_MULTI_SPACE = re.compile(r"[ \t]+")
RE_MULTI_NL = re.compile(r"\n{3,}")
RE_HYPHEN_LINEBREAK = re.compile(r"(\w)[\-‐-–—]\n(\w)")  # palabra-\ncontinuación
RE_SOFT_HYPHEN = re.compile("\u00AD")
RE_PAGE_NUM = re.compile(r"^\s*(page|pág(?:ina)?)\s*\d+\s*(of|de)\s*\d+\s*$", re.IGNORECASE)
RE_ONLY_PUNCT = re.compile(r"^\s*[\W_]+\s*$")
RE_LINE_HAS_LETTER = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]")

# -------------------------
# Artefactos típicos de export/visor / SEC
# -------------------------

# Ej: "2/17/26, 2:53 AM"
RE_TIMESTAMP_LINE = re.compile(
    r"^\s*\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}\s*(AM|PM)\s*$",
    re.IGNORECASE
)

# Ej: "nvda-20250126" (o "amd-20240201" etc)
RE_DOCID_LINE = re.compile(r"^\s*(nvda|amd)[-_]\d{6,8}\s*$", re.IGNORECASE)

# Ej: "6/116"
RE_PAGE_FRACTION_LINE = re.compile(r"^\s*\d{1,4}\s*/\s*\d{1,4}\s*$")

# URLs del SEC (aparecen en cada página/bloque)
RE_URL_LINE = re.compile(r"^\s*https?://\S+\s*$", re.IGNORECASE)
RE_SEC_ARCHIVES_URL = re.compile(r"^\s*https?://(www\.)?sec\.gov/Archives/\S+\s*$", re.IGNORECASE)

# "1" / "Document" (a veces vienen en dos líneas)
RE_ONLY_NUMBER = re.compile(r"^\s*\d+\s*$")
RE_DOCUMENT_WORD = re.compile(r"^\s*Document\s*$", re.IGNORECASE)
RE_NUM_DOCUMENT_COMBINED = re.compile(r"^\s*\d+\s+Document\s*$", re.IGNORECASE)

# filenames .htm/.html tipo amd-12312016x10k.htm
RE_SEC_HTML_FILENAME = re.compile(r"^\s*(nvda|amd)-[A-Za-z0-9]+\.htm(l)?\s*$", re.IGNORECASE)

# -------------------------
# Trade marks: mantener pero normalizar
# -------------------------

# Símbolos unicode
RE_TRADEMARKS = re.compile(r"[®©™]")

# Casos donde viene como texto pegado: 360TM -> 360 (TM)
RE_TM_LITERAL_JOINED = re.compile(r"(\w)(TM|R|C)\b")  # muy conservador, luego lo acotamos en función

# -------------------------
# Table of Contents (TOC)
# -------------------------

RE_TABLE_OF_CONTENTS = re.compile(r"^\s*Table of Contents\s*$", re.IGNORECASE)
RE_TOC_ITEM = re.compile(r"^\s*(Part\s+[IVXLC]+|Item\s+\d+[A-Z]?\.\s+.+)\s*$", re.IGNORECASE)

# bullets comunes
BULLETS = {
    "•": "-",
    "◦": "-",
    "▪": "-",
    "–": "-",
    "—": "-",
    "●": "-",
    "·": "-",
}

# comillas fancy -> ascii
QUOTE_MAP = str.maketrans({
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
})

DASH_MAP = str.maketrans({
    "‐": "-", "-": "-", "‒": "-", "–": "-", "—": "-", "―": "-",
})


def normalize_unicode(s: str) -> str:
    # Quita BOM, normaliza Unicode, elimina soft hyphen
    s = s.replace(BOM, "")
    s = RE_SOFT_HYPHEN.sub("", s)
    s = unicodedata.normalize("NFKC", s)

    # Mantener ® ™ © pero normalizados a texto estable
    # - ponemos espacios alrededor para evitar pegotes y luego colapsamos
    s = s.replace("®", " (R) ").replace("™", " (TM) ").replace("©", " (C) ")

    # Traducciones tipográficas
    s = s.translate(QUOTE_MAP).translate(DASH_MAP)

    # bullets a "-"
    for k, v in BULLETS.items():
        s = s.replace(k, v)

    # Colapsa espacios (por si el replace metió dobles)
    s = RE_MULTI_SPACE.sub(" ", s).strip()

    # Arreglo conservador: "360TM" (sin símbolo) -> "360 (TM)"
    # OJO: no tocamos palabras como "SYSTEM" porque el patrón exige final de palabra (TM|R|C) y lo aplicamos solo a dígitos/letras pegadas
    s = re.sub(r"(\d)(TM)\b", r"\1 (TM)", s)
    s = re.sub(r"(\w)(TM)\b", r"\1 (TM)", s)  # XboxTM -> Xbox (TM) (si aparece así)

    return s


def fix_hyphenation(s: str) -> str:
    # Une cortes por guion al final de línea: "infor-\nmación" -> "información"
    return RE_HYPHEN_LINEBREAK.sub(r"\1\2", s)


def normalize_whitespace(s: str) -> str:
    # Normaliza saltos de línea a \n, recorta espacios por línea, colapsa espacios
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for line in s.split("\n"):
        line = line.replace("\t", " ")
        line = RE_MULTI_SPACE.sub(" ", line).strip()
        lines.append(line)
    s = "\n".join(lines)
    s = RE_MULTI_NL.sub("\n\n", s).strip() + "\n"
    return s


# -------------------------
# Headers/footers repetidos
# -------------------------

def fingerprint_line(line: str) -> str:
    # Fingerprint robusto: lower + colapsa dígitos + quita espacios
    x = line.lower()
    x = re.sub(r"\d", "0", x)
    x = RE_MULTI_SPACE.sub(" ", x).strip()
    return hashlib.md5(x.encode("utf-8")).hexdigest()


def detect_repeated_headers_footers(
    lines: List[str],
    min_line_len: int = 25,
    min_repeat: int = 4,
    top_k: int = 3,
    bottom_k: int = 3
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """
    Heurística: mira primeras top_k líneas y últimas bottom_k líneas de cada "página".
    Como no siempre hay marcadores de página, usamos un truco:
      - Consideramos 'bloques' separados por líneas vacías dobles como pseudo-páginas.
    Cuenta fingerprints repetidos.
    """
    blocks: List[List[str]] = []
    cur: List[str] = []
    for ln in lines:
        if ln == "":
            if cur:
                blocks.append(cur)
                cur = []
            continue
        cur.append(ln)
    if cur:
        blocks.append(cur)

    top_counts: Dict[str, int] = {}
    bot_counts: Dict[str, int] = {}

    for b in blocks:
        top = b[:top_k]
        bot = b[-bottom_k:] if len(b) >= 1 else []

        for ln in top:
            if len(ln) < min_line_len:
                continue
            if not RE_LINE_HAS_LETTER.search(ln):
                continue
            fp = fingerprint_line(ln)
            top_counts[fp] = top_counts.get(fp, 0) + 1

        for ln in bot:
            if len(ln) < min_line_len:
                continue
            if not RE_LINE_HAS_LETTER.search(ln):
                continue
            fp = fingerprint_line(ln)
            bot_counts[fp] = bot_counts.get(fp, 0) + 1

    top_counts = {k: v for k, v in top_counts.items() if v >= min_repeat}
    bot_counts = {k: v for k, v in bot_counts.items() if v >= min_repeat}
    return top_counts, bot_counts


def remove_headers_footers(
    lines: List[str],
    min_line_len: int = 25,
    min_repeat: int = 4,
    top_k: int = 3,
    bottom_k: int = 3
) -> List[str]:
    top_counts, bot_counts = detect_repeated_headers_footers(
        lines, min_line_len=min_line_len, min_repeat=min_repeat, top_k=top_k, bottom_k=bottom_k
    )

    if not top_counts and not bot_counts:
        return lines

    out = []
    for ln in lines:
        if ln == "":
            out.append(ln)
            continue
        if len(ln) >= min_line_len and RE_LINE_HAS_LETTER.search(ln):
            fp = fingerprint_line(ln)
            if fp in top_counts or fp in bot_counts:
                continue
        out.append(ln)

    return out


# -------------------------
# Table of Contents (remoción)
# -------------------------

def remove_table_of_contents(lines: List[str]) -> List[str]:
    out: List[str] = []
    skipping = False

    for ln in lines:
        if RE_TABLE_OF_CONTENTS.match(ln):
            skipping = True
            continue

        if skipping:
            # Inicio claro de contenido real del 10-K
            if re.match(r"^\s*Item\s+1[AB]?\.", ln, re.IGNORECASE):
                skipping = False
                out.append(ln)
                continue

            if RE_TOC_ITEM.match(ln):
                continue

            if ln.strip() == "" or ln.strip().isdigit() or RE_PAGE_FRACTION_LINE.match(ln):
                continue

            # Si parece texto largo con letras, asumimos que ya es contenido
            if len(ln) > 80 and RE_LINE_HAS_LETTER.search(ln):
                skipping = False
                out.append(ln)
            continue

        out.append(ln)

    return out


# -------------------------
# Limpieza por línea (conservadora con números)
# -------------------------

def is_sec_noise_line(ln: str) -> bool:
    if RE_SEC_ARCHIVES_URL.match(ln):
        return True
    if RE_URL_LINE.match(ln):
        return True
    if RE_NUM_DOCUMENT_COMBINED.match(ln):
        return True
    if RE_DOCUMENT_WORD.match(ln):
        return True
    if RE_SEC_HTML_FILENAME.match(ln):
        return True
    return False


def is_clearly_noise_neighbor(ln: str) -> bool:
    """Vecino que indica que el número solo es artefacto."""
    if ln is None:
        return False
    if ln.strip() == "":
        return True
    if RE_TIMESTAMP_LINE.match(ln):
        return True
    if RE_DOCID_LINE.match(ln):
        return True
    if RE_PAGE_FRACTION_LINE.match(ln):
        return True
    if is_sec_noise_line(ln):
        return True
    if RE_TABLE_OF_CONTENTS.match(ln):
        return True
    return False


def should_drop_standalone_number(lines: List[str], i: int) -> bool:
    """
    Regla CONSERVADORA:
    - NO borramos números solos por estar después de un párrafo (peligroso).
    - Solo borramos si el contexto indica que es "page number"/artefacto:
        * número seguido o precedido por "Document", timestamp, docid, page fraction, URL SEC, etc.
        * o está aislado entre líneas vacías (bloque separador típico de export)
    """
    ln = lines[i]
    if not RE_ONLY_NUMBER.match(ln):
        return False

    prev_ln = lines[i - 1] if i - 1 >= 0 else None
    next_ln = lines[i + 1] if i + 1 < len(lines) else None

    # Caso típico: "1" + "Document"
    if next_ln is not None and RE_DOCUMENT_WORD.match(next_ln):
        return True

    # Vecinos con ruido fuerte
    if is_clearly_noise_neighbor(prev_ln) or is_clearly_noise_neighbor(next_ln):
        # OJO: si el vecino es solo blank, pedimos ambos blank para borrar por aislamiento
        if (prev_ln is not None and prev_ln.strip() == "") and (next_ln is not None and next_ln.strip() == ""):
            return True
        # Si el vecino es un marcador claro (Document/timestamp/docid/url/pagefraction), se borra
        if (prev_ln is not None and prev_ln.strip() != "") or (next_ln is not None and next_ln.strip() != ""):
            # aquí ya sabemos que alguno fue ruido claro, no solo blank
            if (prev_ln and (RE_TIMESTAMP_LINE.match(prev_ln) or RE_DOCID_LINE.match(prev_ln) or RE_PAGE_FRACTION_LINE.match(prev_ln) or is_sec_noise_line(prev_ln))) \
               or (next_ln and (RE_TIMESTAMP_LINE.match(next_ln) or RE_DOCID_LINE.match(next_ln) or RE_PAGE_FRACTION_LINE.match(next_ln) or is_sec_noise_line(next_ln) or RE_DOCUMENT_WORD.match(next_ln))):
                return True

    return False


def clean_lines(lines: List[str], drop_pagenums: bool = True, drop_punct_lines: bool = True) -> List[str]:
    out: List[str] = []
    i = 0
    n = len(lines)

    while i < n:
        ln = lines[i]

        # descarta líneas tipo "Page 3 of 120" / "Página 3 de 120"
        if drop_pagenums and RE_PAGE_NUM.match(ln):
            i += 1
            continue

        # artefactos de visor/export
        if RE_TIMESTAMP_LINE.match(ln) or RE_DOCID_LINE.match(ln) or RE_PAGE_FRACTION_LINE.match(ln):
            i += 1
            continue

        # ruido SEC (URLs / Document / filenames .htm)
        if is_sec_noise_line(ln):
            i += 1
            continue

        # Caso especial: "1" y luego "Document"
        if RE_ONLY_NUMBER.match(ln) and i + 1 < n and RE_DOCUMENT_WORD.match(lines[i + 1]):
            i += 2
            continue

        # NÚMEROS SUELTOS: solo si es claramente artefacto
        if should_drop_standalone_number(lines, i):
            i += 1
            continue

        # normaliza espacios internos
        ln = RE_MULTI_SPACE.sub(" ", ln).strip()

        # descarta líneas solo con puntuación/ruido
        if drop_punct_lines and ln and RE_ONLY_PUNCT.match(ln):
            i += 1
            continue

        out.append(ln)
        i += 1

    return out


def clean_text(
    text: str,
    rm_headers_footers: bool = False,
    min_line_len: int = 25,
    min_repeat: int = 4,
    rm_toc: bool = True,
) -> str:
    text = normalize_unicode(text)
    text = fix_hyphenation(text)
    text = normalize_whitespace(text)

    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]

    lines = clean_lines(lines, drop_pagenums=True, drop_punct_lines=True)

    if rm_toc:
        lines = remove_table_of_contents(lines)

    if rm_headers_footers:
        lines = remove_headers_footers(
            lines,
            min_line_len=min_line_len,
            min_repeat=min_repeat,
            top_k=3,
            bottom_k=3,
        )

    s = "\n".join([ln.rstrip() for ln in lines]).strip()
    s = RE_MULTI_NL.sub("\n\n", s) + "\n"
    return s


# -------------------------
# IO / CLI
# -------------------------

def iter_txt_files(in_dir: Path) -> List[Path]:
    return sorted([p for p in in_dir.rglob("*.txt") if p.is_file()])


def safe_relpath(p: Path, root: Path) -> Path:
    try:
        return p.relative_to(root)
    except Exception:
        return Path(p.name)


def main():
    ap = argparse.ArgumentParser(description="Sanitiza textos OCR .txt para NLP.")
    ap.add_argument("in_dir", type=str, help="Carpeta con .txt (ej: /home/gperalta/10-k_nvda_amd_2016_2025/txt)")
    ap.add_argument("--out", type=str, default=None, help="Carpeta salida (default: <in_dir>_clean)")
    ap.add_argument("--rm_headers_footers", action="store_true", help="Intenta remover headers/footers repetidos")
    ap.add_argument("--min_line_len", type=int, default=25, help="Largo mínimo para considerar header/footer")
    ap.add_argument("--min_repeat", type=int, default=4, help="Repeticiones mínimas para considerar header/footer")
    ap.add_argument("--no_toc", action="store_true", help="No remover Table of Contents (por defecto sí remueve).")
    ap.add_argument("--suffix", type=str, default="_clean", help="Sufijo para archivos (si se escribe en misma carpeta)")
    ap.add_argument("--inplace", action="store_true", help="Escribe al lado del original (NO recomendado).")
    ap.add_argument("--dry_run", action="store_true", help="No escribe archivos, solo reporta.")
    args = ap.parse_args()

    in_dir = Path(args.in_dir).expanduser().resolve()
    if not in_dir.exists() or not in_dir.is_dir():
        print(f"[ERROR] in_dir no existe o no es carpeta: {in_dir}", file=sys.stderr)
        sys.exit(2)

    if args.out is None:
        out_dir = Path(str(in_dir) + "_clean")
    else:
        out_dir = Path(args.out).expanduser()
    out_dir = out_dir.resolve()

    files = iter_txt_files(in_dir)
    if not files:
        print(f"[WARN] No encontré .txt en: {in_dir}")
        return

    if not args.dry_run and not args.inplace:
        out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] in_dir = {in_dir}")
    print(f"[INFO] files  = {len(files)}")
    if args.inplace:
        print(f"[INFO] mode   = inplace (crea *_clean.txt al lado)")
    else:
        print(f"[INFO] out_dir = {out_dir}")
    print(f"[INFO] rm_headers_footers = {args.rm_headers_footers} (min_line_len={args.min_line_len}, min_repeat={args.min_repeat})")
    print(f"[INFO] rm_toc = {not args.no_toc}")
    if args.dry_run:
        print("[INFO] dry_run = True (no se escribirán archivos)")

    n_ok, n_skip, n_err = 0, 0, 0

    for p in files:
        try:
            raw = p.read_text(encoding="utf-8", errors="replace")

            cleaned = clean_text(
                raw,
                rm_headers_footers=args.rm_headers_footers,
                min_line_len=args.min_line_len,
                min_repeat=args.min_repeat,
                rm_toc=(not args.no_toc),
            )

            if cleaned.strip() == "":
                print(f"[SKIP] vacío tras limpieza: {p}")
                n_skip += 1
                continue

            if args.inplace:
                out_path = p.with_name(p.stem + args.suffix + p.suffix)
                out_path.parent.mkdir(parents=True, exist_ok=True)
            else:
                rel = safe_relpath(p, in_dir)
                out_path = out_dir / rel
                out_path.parent.mkdir(parents=True, exist_ok=True)

            if not args.dry_run:
                out_path.write_text(cleaned, encoding="utf-8")

            n_ok += 1

        except Exception as e:
            print(f"[ERR] {p}: {e}", file=sys.stderr)
            n_err += 1

    print(f"[DONE] ok={n_ok} skip={n_skip} err={n_err}")


if __name__ == "__main__":
    main()