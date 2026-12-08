import re
from core import *
from core import _cost

RISK = {"section","act","penalty","fine","bond","bonds","consent","guardian","guardianship","legal","liable","offence","visa","law"}
COMPARE = {"compare","difference","differ","both","versus","vs","relate","relationship"}
STOP = {"what","which","does","that","this","with","from","have","where","when","about","into","their","there","under","shall","would","could"}

def idk(text):
    t = text.lower().replace("’", "'")
    return "don't know" in t or "do not know" in t

def estimate(q):
    hits = retrieve(q, 4)
    qw = set(re.findall(r"[a-z0-9]+", q.lower()))
    words = {w for w in qw if len(w) > 3 and w not in STOP}
    ctx = " ".join(c["text"].lower() for c, _ in hits)
    overlap = sum(w in ctx for w in words) / max(len(words), 1)
    risky = bool(qw & RISK) or hits[0][0]["source_type"] in ("legal", "gov")
    hard = len(q.split()) > 25 or bool(qw & COMPARE)
    tier = 3 if (risky or hard) else (2 if overlap >= 0.5 else 1)
    return tier, overlap

def verify(q, answer):
    ctx = "\n\n".join(c["text"] for c, _ in retrieve(q, 4))
    d = llm(SMALL, f"Context:\n{ctx}\n\nQuestion: {q}\nAnswer: {answer}\n\n"
                   "Is every claim in the answer supported by the context? Reply with one word: SUPPORTED or UNSUPPORTED.")
    m = re.match(r"\W*(UNSUPPORTED|SUPPORTED)\b", d["text"].upper())
    return bool(m) and m.group(1) == "SUPPORTED", d

def route(q):
    tier, ov = estimate(q)
    start, path, calls = tier, [], 0
    lat = tok = cost = 0
    while True:
        if tier == 1:
            r = run_small(q)
        elif tier == 2:
            r = run_rag(q, SMALL)
        else:
            r = run_rag(q, BIG)
        calls += 1
        lat += r.latency_s; tok += r.tokens_in + r.tokens_out; cost += r.cost
        path.append(r.component)
        ok = not idk(r.answer)
        if tier == 3 and ok:
            ok, d = verify(q, r.answer)
            calls += 1; path.append("verify")
            lat += d["latency"]; tok += d["tin"] + d["tout"]; cost += _cost(SMALL, d)
        if ok or tier == 3:
            break
        tier += 1
    conf = "abstained" if idk(r.answer) else ("high" if ok else "low")
    return {"answer": r.answer, "confidence": conf, "start": start, "overlap": round(ov, 2),
            "path": path, "calls": calls, "latency": lat, "tokens": tok, "cost": cost}