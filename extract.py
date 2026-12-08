import fitz  # PyMuPDF
import re

# ---------- functions ----------

def extract_pdf(path):
    doc = fitz.open(path)
    pages = []
    for page in doc:
        h = page.rect.height
        blocks = page.get_text("blocks", sort=True)
        kept = []
        for x0, y0, x1, y1, text, *_ in blocks:
            if y0 < 50 or y1 > h - 50:   # skip header/footer zone
                continue
            kept.append(text)
        pages.append("\n".join(kept))
    return "\n".join(pages)


def clean(text):
    text = re.sub(r"-\n(\w)", r"\1", text)          # rejoin hyphenated words
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)     # single newlines -> spaces
    text = re.sub(r"\n{3,}", "\n\n", text)
    m = list(re.finditer(r"\n\s*References\s*\n", text))
    if m:
        text = text[:m[-1].start()]                  # cut references section
    return text.strip()


# ---------- run it ----------

pdfs = ["docs/visuallyimpair.pdf"]   # <- your file names

for name in pdfs:
    text = clean(extract_pdf(name))
    out_name = name.replace(".pdf", ".txt")
    with open(out_name, "w", encoding="utf-8") as f:
        f.write(text)
    print(name, "->", out_name, "|", len(text), "characters")