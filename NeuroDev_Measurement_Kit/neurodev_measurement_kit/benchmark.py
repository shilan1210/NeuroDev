from __future__ import annotations
import argparse, csv, json, statistics, time
from pathlib import Path
from typing import Callable
import numpy as np
import neurodev_adapter as app

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def retrieval_metrics(rows, method, query_type):
    selected = [r for r in rows if r["query_type"] == query_type]
    ranks=[]
    for row in selected:
        ranked = method(row["query"], 5)
        try: rank = ranked.index(row["expected_memory_id"]) + 1
        except ValueError: rank = 0
        ranks.append(rank)
    n=len(ranks)
    return {
        "method": method.__name__, "query_type": query_type, "n": n,
        "recall_at_1": sum(r == 1 for r in ranks)/n if n else 0,
        "recall_at_3": sum(0 < r <= 3 for r in ranks)/n if n else 0,
        "recall_at_5": sum(0 < r <= 5 for r in ranks)/n if n else 0,
        "mrr": sum((1/r if r else 0) for r in ranks)/n if n else 0
    }

def run_retrieval():
    app.seed_dataset(load_jsonl(DATA/"memories.jsonl"))
    rows=load_jsonl(DATA/"retrieval_queries.jsonl")
    results=[]
    for method in (app.search_keyword, app.search_vector):
        for qt in ("same_word","paraphrase"):
            results.append(retrieval_metrics(rows, method, qt))
    write_csv(OUT/"retrieval_metrics.csv", results)
    print_rows("Retrieval metrics",results)

def run_cross_session():
    app.prepare_benchmark()
    facts=load_jsonl(DATA/"cross_session_facts.jsonl")
    # Store facts in session A, clear Redis, then ask in session B.
    # The stateless baseline receives no fact context; keyword baseline receives retrieved text.
    results=[]
    for system in ("stateless","keyword","neurodev"):
        counts={"correct":0,"partly_correct":0,"incorrect":0}
        detail=[]
        for fact in facts:
            session_a=app.new_session()
            app.tell_neurodev(session_a, fact["fact"])
            app.clear_redis()
            session_b=app.new_session()
            if system=="stateless":
                answer=app.ask_stateless(fact["question"])
            elif system=="keyword":
                ids=app.search_keyword(fact["question"],5)
                # Baseline adapter is responsible for obtaining/formatting text for those IDs.
                answer=app.ask_keyword_baseline(fact["question"], "\n".join(ids))
            else:
                answer=app.ask_neurodev(session_b,fact["question"])
            print(f"\n[{system}] {fact['fact_id']} QUESTION: {fact['question']}\nANSWER: {answer}")
            label=input("Human label (c=correct, p=partly correct, i=incorrect): ").strip().lower()
            key={"c":"correct","p":"partly_correct","i":"incorrect"}.get(label)
            if not key: raise ValueError("Enter c, p, or i")
            counts[key]+=1
            detail.append({"system":system,"fact_id":fact["fact_id"],"question":fact["question"],"answer":answer,"label":key})
        n=len(facts)
        results.append({"system":system,**counts,"accuracy":counts["correct"]/n if n else 0,"n":n})
        write_csv(OUT/f"cross_session_{system}_details.csv",detail)
    write_csv(OUT/"cross_session_summary.csv",results)
    print_rows("Cross-session summary",results)

def run_answer_quality():
    app.seed_dataset(load_jsonl(DATA/"memories.jsonl"))
    questions=load_jsonl(DATA/"project_questions.jsonl")
    detail=[]
    for q in questions:
        for system in ("stateless","neurodev"):
            sid=app.new_session()
            answer=app.ask_stateless(q["question"]) if system=="stateless" else app.ask_neurodev(sid,q["question"])
            print(f"\n[{system}] {q['question']}\nREFERENCE: {q['reference_answer']}\nANSWER: {answer}")
            detail.append({"question_id":q["question_id"],"system":system,"question":q["question"],
                           "reference_answer":q["reference_answer"],"answer":answer})
    write_csv(OUT/"answer_quality_answers.csv",detail)
    # Three raters independently fill this template. Score 1-5.
    with (OUT/"answer_quality_ratings_template.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["question_id","system","rater_id","relevance_1to5","correctness_1to5","avoids_reasking_1to5"])
        w.writeheader()
        for d in detail:
            for rater in ("R1","R2","R3"):
                w.writerow({"question_id":d["question_id"],"system":d["system"],"rater_id":rater})
    print("Answers saved. Have 3 raters independently complete answer_quality_ratings_template.csv.")

def summarize_ratings():
    path=OUT/"answer_quality_ratings_template.csv"
    rows=list(csv.DictReader(path.open(encoding="utf-8")))
    grouped={}
    for r in rows:
        key=r["system"]; grouped.setdefault(key,{"relevance":[],"correctness":[],"avoids_reasking":[]})
        for col in grouped[key]:
            value=r[col+"_1to5"]
            if value.strip(): grouped[key][col].append(float(value))
    summary=[]
    for system,vals in grouped.items():
        means={k:(statistics.mean(v) if v else None) for k,v in vals.items()}
        available=[x for x in means.values() if x is not None]
        summary.append({"system":system,**means,"overall_mean_of_three":statistics.mean(available) if len(available)==3 else None})
    write_csv(OUT/"answer_quality_summary.csv",summary)
    print_rows("Answer quality summary",summary)

def timed_samples(fn: Callable, n=50):
    samples=[]
    for i in range(n):
        start=time.perf_counter()
        fn(i)
        samples.append((time.perf_counter()-start)*1000)
    return {"p50_ms":statistics.median(samples),"p95_ms":float(np.percentile(samples,95)),"runs":n}

def run_latency():
    app.seed_dataset(load_jsonl(DATA/"memories.jsonl"))
    n=50
    sid=app.new_session()
    stages={
      "redis_context_read":lambda i:app.timed_redis_read(sid),
      "postgres_query":lambda i:app.timed_postgres_query("NeuroDev memory benchmark"),
      "query_embedding":lambda i:app.timed_query_embedding(f"benchmark query {i}"),
      "pgvector_similarity_search":lambda i:app.timed_vector_search(app.timed_query_embedding(f"vector benchmark {i}"),5),
      "llm_call":lambda i:app.timed_llm_call("Reply briefly: NeuroDev latency benchmark."),
      "end_to_end":lambda i:app.timed_end_to_end(sid,f"Give a short answer for latency test {i}")
    }
    results=[]
    for name,fn in stages.items():
        stats=timed_samples(fn,n)
        results.append({"stage":name,**stats})
    write_csv(OUT/"latency_metrics.csv",results)
    print_rows("Latency (milliseconds)",results)

def write_csv(path,rows):
    if not rows: return
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

def print_rows(title,rows):
    print("\n"+title)
    for r in rows: print(r)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("experiment",choices=["retrieval","cross-session","answer-quality","summarize-ratings","latency"])
    args=p.parse_args()
    {"retrieval":run_retrieval,"cross-session":run_cross_session,"answer-quality":run_answer_quality,
     "summarize-ratings":summarize_ratings,"latency":run_latency}[args.experiment]()
