import os
import re
import csv
from pathlib import Path
import fitz  # PyMuPDF

IN_DIR = Path("/home/gperalta/10-k_nvda_amd_2016_2025/pdfs")
OUT_DIR = Path("/home/gperalta/10-k_nvda_amd_2016_2025/txt")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def normalize(text: str) -> str:
    # Limpieza suave (no destruye contenido)
    text = text.replace("\r", "")
    text = re.sub(r"[ \t]+\n", "\n", text)     # trailing spaces
    text = re.sub(r"\n{4,}", "\n\n\n", text)   # collapse huge gaps
    return text.strip()

def extract_pdf_text(pdf_path: Path) -> tuple[str, int]:
    doc = fitz.open(pdf_path)
    parts = []
    for page in doc:
        parts.append(page.get_text("text"))
    full = "\n".join(parts)
    return full, doc.page_count

def main():
    pdfs = sorted(IN_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in: {IN_DIR}")

    manifest_path = OUT_DIR / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pdf", "txt", "pages", "chars", "likely_scanned"])

        for pdf in pdfs:
            txt, pages = extract_pdf_text(pdf)
            txt = normalize(txt)

            out_txt = OUT_DIR / (pdf.stem + ".txt")
            out_txt.write_text(txt, encoding="utf-8")

            chars = len(txt)
            # heurística: si hay muy pocos chars por página, probablemente es escaneado o raro
            cpp = chars / max(pages, 1)
            likely_scanned = 1 if cpp < 500 else 0

            w.writerow([pdf.name, out_txt.name, pages, chars, likely_scanned])
            print(f"[OK] {pdf.name} -> {out_txt} | pages={pages} chars={chars} cpp={cpp:.1f}")

    print(f"\nManifest -> {manifest_path}")

if __name__ == "__main__":
    main()