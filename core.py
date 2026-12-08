import os, json, time, hashlib
from dataclasses import dataclass, field
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

EMBED_MODEL = "gemini-embedding-2"
SMALL = "gemini-3.5-flash-lite"    # small/cheap model, pick from client.models.list()
BIG = "gemini-3.6-flash"   # your old Flash model
# price per 1M tokens (input, output): copy from Google's pricing page
PRICE = {SMALL: (0.30, 2.50), BIG: (0.75, 3.75)}
SLEEP = 13    

chunks = json.load(open("chunks.json", encoding="utf-8"))
vecs = np.load("vectors.npy")
vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

CACHE_FILE = "cache.json"
cache = json.load(open(CACHE_FILE)) if os.path.exists(CACHE_FILE) else {}

def _cached(key, fn):
    k = hashlib.sha256(key.encode()).hexdigest()
    if k not in cache:
        cache[k] = fn()
        time.sleep(SLEEP)
        json.dump(cache, open(CACHE_FILE, "w"))
    return cache[k]

@dataclass
class Result:
    answer: str
    component: str
    latency_s: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    sources: list = field(default_factory=list)
    top_score: float = 0.0

def _retry(fn):
    for a in range(8):
        try:
            return fn()
        except Exception as e:
            s = str(e)
            print("retry", a + 1, s[:120])
            if "429" in s:
                time.sleep(60)
            elif "503" in s or "UNAVAILABLE" in s:
                time.sleep(min(20 * (a + 1), 120))   # 20, 40, 60... up to 120 s
            else:
                time.sleep(5 * (a + 1))
    raise RuntimeError("API failed 8 times")

def llm(model, prompt):
    def call():
        def once():
            t = time.time()
            try:
                r = client.models.generate_content(
                    model=model, contents=prompt,
                    config=types.GenerateContentConfig(max_output_tokens=4096, temperature=0))
            except Exception as e:
                print("FAILED MODEL:", model, "|", str(e)[:60])
                raise
            return r, time.time() - t
        r, lat = _retry(once)
        u = r.usage_metadata
        return {"text": r.text or "", "latency": lat,
                "tin": u.prompt_token_count or 0,
                "tout": (u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)}
    return _cached(model + "||" + prompt, call)

def _cost(model, d):
    pi, po = PRICE.get(model, (0, 0))
    return (d["tin"] * pi + d["tout"] * po) / 1e6

def retrieve(q, k=4):
    def call():
        r = _retry(lambda: client.models.embed_content(
            model=EMBED_MODEL, contents=[q],
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")))
        return r.embeddings[0].values
    qv = np.array(_cached("emb||" + q, call))
    qv = qv / np.linalg.norm(qv)
    scores = vecs @ qv
    idx = np.argsort(-scores)[:k]
    return [(chunks[i], float(scores[i])) for i in idx]

def _label(c):
    return c["doc"] + (f" s.{c['section']}" if c["section"] else "")

def run_small(q):
    d = llm(SMALL, f"Answer briefly and accurately. If you are not sure, say \"I don't know\".\n\nQuestion: {q}")
    return Result(d["text"], "small", d["latency"], d["tin"], d["tout"], _cost(SMALL, d))

def run_rag(q, model, k=4):
    hits = retrieve(q, k)
    ctx = "\n\n".join(f"[{_label(c)}] {c['text']}" for c, _ in hits)
    prompt = ("Answer ONLY from the context below. If the context does not contain the answer, "
              "reply exactly: I don't know. Mention the source in brackets.\n\n"
              f"Context:\n{ctx}\n\nQuestion: {q}")
    d = llm(model, prompt)
    name = "rag_big" if model == BIG else "rag_small"
    return Result(d["text"], name, d["latency"], d["tin"], d["tout"], _cost(model, d),
                  [_label(c) for c, _ in hits], hits[0][1])

