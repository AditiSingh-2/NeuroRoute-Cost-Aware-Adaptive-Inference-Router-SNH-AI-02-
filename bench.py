import json, re
from core import *
from router import route, idk
import statistics


qs = json.load(open("questions.json", encoding="utf-8"))

def norm(s):
    return re.sub(r"[\s\-]", "", s.lower())

def correct(q, ans):
    if not q["answerable"]:
        return idk(ans)
    a = norm(ans)
    return any(norm(k) in a for k in q["keywords"])

rows = {"fixed": [], "router": []}
rubric_out = []

for q in qs:
    try:
        b = run_rag(q["q"], BIG)
        r = route(q["q"])
    except Exception as e:
        print("STOPPED:", str(e)[:200])
        print("Quota or API problem. Finished work is cached, so run again later to continue.")
        break

    if "criteria" in q:
        rubric_out.append({"q": q["q"], "criteria": q["criteria"], "max_score": q["max_score"],
                           "fixed_answer": b.answer, "router_answer": r["answer"],
                           "router_path": r["path"], "score_fixed": None, "score_router": None})
        print("RUBRIC |", q["q"][:50], "| router path:", "->".join(r["path"]))
        continue

    rows["fixed"].append({"tier": q["tier"], "ok": correct(q, b.answer), "lat": b.latency_s,
                          "tok": b.tokens_in + b.tokens_out, "cost": b.cost, "calls": 1})
    steps = [p for p in r["path"] if p != "verify"]
    rows["router"].append({"tier": q["tier"], "ok": correct(q, r["answer"]), "lat": r["latency"],
                           "tok": r["tokens"], "cost": r["cost"], "calls": r["calls"],
                           "escalated": len(steps) > 1, "path": "->".join(r["path"]),
                           "confidence": r["confidence"]})
    print(q["q"][:50], "| fixed:", rows["fixed"][-1]["ok"], "| router:", rows["router"][-1]["ok"],
          "|", rows["router"][-1]["path"])


def summary(name, rs):
    n = len(rs)
    if not n:
        return
    print(f"{name:7} acc {sum(x['ok'] for x in rs)}/{n} | median latency {statistics.median(x['lat'] for x in rs):.1f}s | "
          f"avg tokens {sum(x['tok'] for x in rs)/n:.0f} | avg cost ${sum(x['cost'] for x in rs)/n:.5f} | "
          f"avg calls {sum(x['calls'] for x in rs)/n:.1f}")
print()
summary("fixed", rows["fixed"])
summary("router", rows["router"])
if rows["router"]:
    print("router escalation rate:", sum(x["escalated"] for x in rows["router"]), "/", len(rows["router"]))
print("\nAccuracy by tier (fixed / router):")
for t in sorted({x["tier"] for x in rows["fixed"]}):
    f = [x for x in rows["fixed"] if x["tier"] == t]
    g = [x for x in rows["router"] if x["tier"] == t]
    print(f"  {t:13} {sum(x['ok'] for x in f)}/{len(f)}  /  {sum(x['ok'] for x in g)}/{len(g)}")

json.dump(rows, open("results.json", "w"), indent=2)
json.dump(rubric_out, open("rubric.json", "w"), indent=2)