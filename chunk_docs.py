import re, json

# ---------- legal: one chunk per section ----------
def split_legal(raw, doc_name):
    chunks, chapter, section, buf = [], "Front matter", None, []

    def flush():
        text = re.sub(r"\s+", " ", " ".join(buf)).strip()
        if text:
            chunks.append({"source_type": "legal", "doc": doc_name,
                           "chapter": chapter, "section": section, "text": text})
        buf.clear()

    in_schedule = False

    for line in raw.splitlines():
        line = line.strip()
        if re.fullmatch(r"(THE\s+)?SCHEDULE\.?", line):            
            flush(); chapter = "THE SCHEDULE"; section = None; in_schedule = True
        elif re.match(r"CHAPTER\s+[IVXLC]+\b", line, re.I):
            flush(); chapter = line; section = None
        elif re.match(r"\d{1,3}[A-Z]?\.\s+\S", line):
            flush()
            n = line.split(".")[0]
            section = f"Schedule-{n}" if in_schedule else n
            buf.append(line)
        else:
            buf.append(line)
    flush()
    return chunks

# ---------- papers and wikipedia: group paragraphs up to ~1000 chars ----------
def split_paragraphs(raw, doc_name, source_type, max_chars=1000):
    chunks, current = [], ""
    for para in re.split(r"\n\s*\n", raw):
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue
        if current and len(current) + len(para) > max_chars:
            chunks.append({"source_type": source_type, "doc": doc_name,
                           "chapter": None, "section": None, "text": current})
            current = para
        else:
            current = (current + " " + para).strip()
    if current:
        chunks.append({"source_type": source_type, "doc": doc_name,
                       "chapter": None, "section": None, "text": current})
    return chunks

def clean_gazette(raw):
    keep = []
    for line in raw.splitlines():
        s = line.strip()
        if re.fullmatch(r"\d{1,3}", s):               # bare page numbers
            continue
        if re.fullmatch(r"SEC\.\s*\d+\]", s):
            continue
        if s.startswith("THE GAZETTE OF INDIA"):
            continue
        if s.startswith("[PART"):
            continue
        if re.fullmatch(r"\d+ of \d{4}\.", s):        # "41 of 2006." notes
            continue
        keep.append(line)
    return "\n".join(keep)

def cap_length(chunks, max_chars=1500):
    out = []
    for c in chunks:
        t = c["text"]
        if len(t) <= max_chars:
            out.append(c)
            continue
        parts, cur = [], ""
        for piece in re.split(r"(?<=[;.:])\s+", t):
            if cur and len(cur) + len(piece) > max_chars:
                parts.append(cur)
                cur = piece
            else:
                cur = (cur + " " + piece).strip()
        if cur:
            parts.append(cur)
        for p in parts:
            out.append({**c, "text": p})
    return out
def clean_fr(raw):
    return re.sub(r"\(\s*printed page \d+\s*\)", "", raw)   # page-break markers

def fix_table(text):
    # mark the start of the table so the header words aren't read as a class name
    text = text.replace(
        "Classes mAP@50 mAP@50:95 Precision Recall",
        "\n\nTable 3 values by class:\n\n",
    )
    pat = r"([A-Z][A-Za-z ]*?)\s+(\d\.\d{3})\s+(\d\.\d{3})\s+(\d\.\d{3})\s+(\d\.\d{3})"

    def row(m):
        n, a, b, c, d = m.groups()
        return f"\n\n{n.strip()}: mAP@50 {a}, mAP@50:95 {b}, precision {c}, recall {d}."

    return re.sub(pat, row, text)

def fix_latency_table(text):
    text = text.replace("−", "-")        # the paper uses a special minus sign
    pat = (r"(\d{1,3}) M\s+(\d+)\s+(-[\d.]+)\s+(\d+)\s+(-[\d.]+)"
           r"\s+(\d+)\s+(-[\d.]+)\s+(\d+)\s+(-[\d.]+)")

    def row(m):
        d, l1, r1, l2, r2, l3, r3, l4, r4 = m.groups()
        return (f"\n\nLPWAN paper, Table 3 (latency and RSSI by packet size and antenna height), "
                f"distance {d} m: "
                f"32-byte packet, 1 m antenna: latency {l1} ms, RSSI {r1}; "
                f"32-byte packet, 2 m antenna: latency {l2} ms, RSSI {r2}; "
                f"64-byte packet, 1 m antenna: latency {l3} ms, RSSI {r3}; "
                f"64-byte packet, 2 m antenna: latency {l4} ms, RSSI {r4}.")

    return re.sub(pat, row, text)
    
# ---------- run ----------
# ---------- run ----------
files = [
    ("docs/legal.txt",          "legal", "Rights of Persons with Disabilities Act 2016", None),
    ("docs/computerv.txt",      "paper", "Computer vision LPWAN assistive paper",        None),
    ("docs/finalbond.txt",      "gov",   "Visa Bond Program final rule (91 FR 48757)",   "2026-08-03"),
    ("docs/visa.txt",           "gov",   "Countries subject to visa bonds",              "2026-10-02"),
    ("docs/dpdp.txt",           "legal", "DPDP Act 2023",                                None),
    ("docs/sample.txt",         "wiki",  "Augmented reality",                            None),
    ("docs/visuallyimpair.txt", "paper",   "Smartphone scene and object recognition paper",  None),

]

all_chunks = []
for path, stype, name, date in files:
    raw = open(path, encoding="utf-8").read()
    if path == "docs/finalbond.txt":
        raw = clean_fr(raw)
    if path == "docs/visuallyimpair.txt":      # <- your file name for this paper
        raw = fix_table(raw)
    if path == "docs/computerv.txt":
        raw = fix_latency_table(raw)
    if stype == "legal":
        c = cap_length(split_legal(clean_gazette(raw), name))
    else:
        c = split_paragraphs(raw, name, stype)
    c = [x for x in c if len(x["text"]) > 80]
    for x in c:
        x["date"] = date
    print(name, "->", len(c), "chunks")
    all_chunks += c
for i, c in enumerate(all_chunks):
    c["id"] = i

with open("chunks.json", "w", encoding="utf-8") as f:
    json.dump(all_chunks, f, indent=2)
print("total:", len(all_chunks))

legal = [c for c in all_chunks if c["source_type"] == "legal"]
print([c["section"] for c in legal])

