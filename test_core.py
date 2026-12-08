from core import client, SMALL, MEDIUM, BIG
import time

for name in (SMALL, MEDIUM, BIG):
    t = time.time()
    try:
        r = client.models.generate_content(model=name, contents="Say hello in five words.")
        print(f"OK   {name}: {r.text.strip()!r}  ({time.time()-t:.1f}s)")
    except Exception as e:
        print(f"FAIL {name}: {str(e)[:300]}")