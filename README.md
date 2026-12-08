# NeuroRoute: Cost-Aware Adaptive Inference Router (SNH-AI-02)

NeuroRoute decides, for each question, how much computation it deserves. Instead of sending every input to the same model, it estimates difficulty and risk, builds a pathway (small model, retrieval plus small model, or retrieval plus a larger model with verification), checks the answer, and escalates if the answer looks unreliable.

It is compared against a fixed pipeline that always uses retrieval plus the larger model.

> The system summarizes what the source documents say. It does not give legal or immigration advice.

## Architecture

```
Question
  -> Complexity estimator (rule-based: risk words, source type, comparison words, length, retrieval overlap)
  -> Pathway selection
       Tier 1: small model, no retrieval
       Tier 2: retrieval + small model
       Tier 3: retrieval + larger model, then verification by the small model
  -> Execution (latency, tokens and estimated cost logged per step)
  -> Confidence check ("I don't know" detection, verifier verdict)
  -> Escalate one tier, or stop
```

**Components (3):** small model (`gemini-3.5-flash-lite`), larger model (`gemini-3.6-flash`) with retrieval, and a verifier (the small model with a separate prompt). Embeddings: `gemini-embedding-2`; retrieval is brute-force cosine similarity in NumPy over 367 chunks.

**Routing rules (hand-written, not learned):**
- Tier 3 if the question contains risk words (act, section, bond, consent, guardian, visa, law...), if the top retrieved chunk is from a legal or government document, if it contains comparison words, or if it is longer than 25 words.
- Otherwise Tier 2 if at least half of the question's content words appear in the retrieved chunks; otherwise Tier 1.
- If an answer is "I don't know", the router escalates one tier. Tier 3 is the last stop; an answer the verifier does not mark SUPPORTED is returned with confidence `low`.
- The confidence value is a label (`high`, `low`, `abstained`), not a calibrated probability.

## Results

13 keyword-graded questions (2 general, 5 single-document, 4 hard, 2 unanswerable), one run each. Estimated cost is computed from token counts and the per-token prices set in `core.py`.

| | Fixed (always RAG + large model) | NeuroRoute |
|---|---|---|
| Accuracy | 11/13 | 12/13 |
| Avg estimated cost per question | $0.00275 | $0.00214 (about 22% lower) |
| Avg tokens per question | 1519 | 1876 (about 23% higher) |
| Median model-call latency | 6.7 s | 13.4 s |
| Avg model calls per question | 1.0 | 1.6 |
| Questions escalated | n/a | 2 / 13 |

| Tier | Fixed | NeuroRoute |
|---|---|---|
| General (no documents needed) | 0/2 | 1/2 |
| Single-document | 5/5 | 5/5 |
| Hard (table values, cross-section) | 4/4 | 4/4 |
| Unanswerable (should refuse) | 2/2 | 2/2 |

**Honest reading**
- On the 11 document-based questions both systems scored 11/11. The +1 accuracy for NeuroRoute comes only from "What is the capital of France?": the fixed pipeline's prompt allows answers only from the documents, so it refuses. This is not evidence that routing improves accuracy.
- The measured benefit is lower estimated cost at equal document accuracy, because the small model handled several questions on its own.
- NeuroRoute used more tokens and had higher median latency than the baseline, because verification and escalation add calls. In this implementation it trades speed for cost.
- Latency was recorded on the free API tier during periods of high demand (503 errors), so latency numbers are unreliable. The median is reported to reduce the effect of spikes.
- One additional cross-paper reasoning question was scored with a rubric (5 points): fixed 0/5, NeuroRoute 0/5. Both refused, because retrieval of 4 chunks did not cover both papers. It is not included in the accuracy table. See `rubric.json`.

## Limitations

- Small evaluation: 13 questions, one run, keyword grading (any listed keyword counts as correct; unanswerable questions pass if the system abstains). Results are indicative, not statistically meaningful.
- Routing thresholds and word lists were set by hand and not tuned on held-out data.
- Escalation always stays inside retrieval. For "What does GPS stand for?" and "mAP@50 for the Laptop class" (not in the document), escalating to the larger model cost more and could not help.
- The verifier is a small model and can approve wrong answers or reject correct ones.
- Cross-document synthesis fails when the needed passages are not all in the top 4 retrieved chunks.
- Tables from two PDFs were converted to text with regular expressions and spot-checked; errors are possible. Figures and images in the papers were not processed.
- Vision, audio and external-tool routing are not implemented. The router only chooses among the three text pathways above.
- Corpus is small (367 chunks), so retrieval at scale was not evaluated.
- Free-tier daily limits on the larger model restricted the benchmark size.

## Sources, licences and disclosure

The source documents are **not included in this repository**. Download them from the links below and place them in `docs/` using the file names in `chunk_docs.py`.

| Document | Source | Licence / status |
|---|---|---|
| Rights of Persons with Disabilities Act, 2016 | Gazette of India (official) | Government publication |
| Digital Personal Data Protection Act, 2023 | Gazette of India (official) | Government publication |
| Alwakid, G.N.; Humayun, M.; Ahmad, Z. Computer-Vision- and Edge-Enabled Real-Time Assistance Framework for Visually Impaired Persons with LPWAN Emergency Signaling. *Sensors* 2025, 25, 7016. https://doi.org/10.3390/s25227016 | MDPI | Open access, CC BY 4.0 (confirm on the paper page) |
| Rahman, F.A.; Pusparani, F.A.; Yeoh, W.L.; Fukuda, O. Smartphone-Based Seamless Scene and Object Recognition for Visually Impaired Persons. *Information* 2025, 16, 808. https://doi.org/10.3390/info16090808 | MDPI | Open access, CC BY 4.0 (confirm on the paper page) |
| Visas: Visa Bond Program, final rule, 91 FR 48757 (3 Aug 2026) | Federal Register (federalregister.gov) | US government document |
| Countries Subject to Visa Bonds | US Department of State, travel.state.gov (page date: DATE_HERE) | US government document |
| Augmented reality | Wikipedia | CC BY-SA |

**Third-party technologies:** Google Gemini API (`gemini-3.5-flash-lite`, `gemini-3.6-flash`, `gemini-embedding-2`) via the `google-genai` SDK; NumPy; python-dotenv; PyMuPDF (PDF text extraction).

**Previous work:** the embedding call with retry and backoff, the cosine-similarity retrieval approach, and the "answer only from the context, otherwise say I don't know" prompt come from my earlier project, *Ask My Docs: RAG Q&A API*. New in this submission: the corpus pipeline, complexity estimator, pathway selection, verifier, escalation logic, cost and token tracking, response cache, and the benchmark against a fixed pipeline.

**AI-assisted development:** an AI assistant (Claude) helped with code and planning. I reviewed the code and can explain how each part works.

## Run it

```bash
pip install google-genai python-dotenv numpy pymupdf
# put GEMINI_API_KEY=your_key in .env
# put the documents in docs/ (see table above)
python chunk_docs.py     # builds chunks.json
python embed.py          # builds vectors.npy
python bench.py          # runs fixed vs NeuroRoute, writes results.json and rubric.json
```

Quick single query:

```bash
python -c "from router import route; print(route('What is augmented reality?'))"
```

## Files

- `core.py` models, cache, retrieval, pathway functions
- `router.py` estimator, verifier, routing and escalation
- `bench.py`, `questions.json`, `results.json`, `rubric.json` evaluation
- `chunk_docs.py`, `embed.py`, `extract.py`, `find.py` corpus preparation
- Not committed: `docs/`, `chunks.json`, `vectors.npy`, `cache.json`, `.env`
