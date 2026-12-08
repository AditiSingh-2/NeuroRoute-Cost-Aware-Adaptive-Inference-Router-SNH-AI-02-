import os
import time
import numpy as np
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

EMBED_MODEL = "gemini-embedding-2"


def embed_texts(texts, task_type):
    for attempt in range(5):
        try:
            response = client.models.embed_content(
                model=EMBED_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            return np.array([e.values for e in response.embeddings])
        except Exception as e:
            wait = 60 if "429" in str(e) else 10 * (attempt + 1)
            print(f"Attempt {attempt + 1} failed: {str(e)[:300]}")
            time.sleep(wait)
    raise RuntimeError("Embedding failed 5 times")



if __name__ == "__main__":
    chunks = json.load(open("chunks.json", encoding="utf-8"))
    texts = [
        c["doc"] + (f", Section {c['section']}" if c["section"] else "") + ": " + c["text"]
        for c in chunks
    ]

    all_vecs, B = [], 50
    for i in range(0, len(texts), B):
        all_vecs.append(embed_texts(texts[i:i + B], "RETRIEVAL_DOCUMENT"))
        print(f"{min(i + B, len(texts))}/{len(texts)}")
        time.sleep(2)

    vectors = np.vstack(all_vecs)
    print("Chunks:", len(chunks), "| Vector shape:", vectors.shape)
    np.save("vectors.npy", vectors)