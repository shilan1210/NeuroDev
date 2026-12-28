# NeuroDev Measurement Kit

This is a reproducible starter harness for the five experiments in the NeuroDev Measurement Checklist.

## Important before running
1. Use a dedicated test environment/database and Redis namespace. Do not clear shared or production Redis.
2. `data/` is a curated starter dataset, not a verified export of your complete repository. Confirm every project fact against the current code/config/README before using it in the final report.
3. The adapter is intentionally unimplemented because exact method names and API routes depend on your current NeuroDev checkout. Implement `neurodev_adapter.py` by calling your real MemoryService, retrieval methods, Redis client, PostgreSQL client and Groq client. Do not replace the TODOs with mock responses.
4. Confirm the actual BGE-M3 vector dimension before using `sql/scalability.sql`. Do not assume 1024 if your Replicate model/config returns another dimension.

## Install
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
pip install numpy psycopg[binary] redis replicate groq
```
Also install the exact dependencies from NeuroDev's own `requirements.txt`.

## Dataset files
- `data/memories.jsonl`: 100 memory rows (20 core facts with five labeled variants).
- `data/retrieval_queries.jsonl`: 50 labeled retrieval queries: same-word and paraphrase forms.
- `data/cross_session_facts.jsonl`: 20 facts/questions.
- `data/project_questions.jsonl`: 20 project questions with reference answers.

The 100 memory records include synthetic variants to reach the recommended N. For a real experiment, replace/add records with 100-200 genuine, non-sensitive project facts and retain unique IDs and known ground truth. Avoid storing secrets, API keys, personal data or confidential user conversations.

## Adapter contract
Implement all functions in `neurodev_adapter.py`. Search functions must return ordered `memory_id` values. `search_vector` must embed with the configured BGE-M3 API and use pgvector. `search_keyword` must use the actual PostgreSQL keyword/full-text method. For keyword baseline in cross-session, pass the actual retrieved memory text to the same Groq model; the skeleton currently passes IDs as a reminder to implement the lookup in the adapter.

## Run
```bash
python benchmark.py retrieval
python benchmark.py cross-session
python benchmark.py answer-quality
# Have 3 independent raters fill results/answer_quality_ratings_template.csv
python benchmark.py summarize-ratings
python benchmark.py latency
python scalability_benchmark.py  # requires DATABASE_URL and pgvector package
```

## Experiment 1: retrieval
The script reports Recall@1/3/5 and MRR separately for keyword/vector and same-word/paraphrase queries. Recall@k = number of queries with the expected memory in top k / number of queries. MRR = average reciprocal rank (0 if absent).

## Experiment 2: cross-session recall
For each of 20 facts: store in session A, clear only the test Redis session namespace, open session B, then ask. Human label each answer:
- c: fully correct
- p: partly correct
- i: incorrect
Accuracy in the checklist is fully-correct count divided by F. Report partial and incorrect counts separately. Ensure each system receives the same facts and question set. For a fair comparison, the keyword-memory baseline must retrieve relevant text and pass it to the same LLM.

## Experiment 3: answer quality
The script saves paired answers for stateless and NeuroDev systems and creates 3 rater rows per answer. Raters score 1-5:
- Relevance
- Correctness
- Avoids re-asking
Average each dimension across all raters/questions, then average the three dimension means for the overall score. Raters should not know which system produced each answer; replace system labels with randomized blind IDs before rating.

## Experiment 4: latency
At least 50 samples per stage. p50 is median; p95 is the 95th percentile. Warm up external services first and report whether timings include network/API time. The provided latency wrapper is a starting point; ensure each timed function measures only the named stage. Record hardware, OS, model and network conditions.

## Experiment 5: pgvector scalability
Run `scalability_benchmark.py` against a dedicated benchmark database; `sql/scalability.sql` contains equivalent reference DDL. Generate 1k/10k/100k embeddings, using actual BGE-M3 vectors (real and synthetic text may be mixed). At each size:
1. Measure exact top-5 search with indexes disabled; run ~50 queries.
2. Measure top-5 with IVFFlat.
3. Measure top-5 with HNSW.
4. Compare each approximate result's IDs against exact top-5: ANN recall = |approx_top5 ∩ exact_top5| / 5, averaged over queries.
Create indexes after data loading, run ANALYZE, and record index parameters. Use identical query vectors for exact and indexed comparisons.

## Output files
CSV files are written under `results/`. Keep raw answers, per-query ranks, ratings and latency samples with the report so results can be audited. The starter runner writes summary metrics; extend it to persist every individual latency sample and retrieved rank before final submission.
