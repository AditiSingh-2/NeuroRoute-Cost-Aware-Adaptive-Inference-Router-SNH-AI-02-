from core import client

for m in ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite"]:
    try:
        client.models.generate_content(model=m, contents="Say hi")
        print(m, "OK")
    except Exception as e:
        print(m, "FAIL", str(e)[:70])