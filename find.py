import json, sys
chunks = json.load(open("chunks.json", encoding="utf-8"))
terms = [t.lower() for t in sys.argv[1:]]
for c in chunks:
    if all(t in c["text"].lower() for t in terms):
        print(c["doc"], "| s.", c["section"], "\n", c["text"][:700], "\n---")