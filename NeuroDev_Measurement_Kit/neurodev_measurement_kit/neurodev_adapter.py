from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import Any

# The measurement scripts run inside the API container.
if "/app" not in sys.path:
    sys.path.insert(0, "/app")

import psycopg
from groq import Groq
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq

from app.config import settings
from app.memory import memory_service
from app.workflow import neurodev_workflow


# Dedicated project for measurement data. Do not use a real user project.
PROJECT_ID = "b6d47d21-7d4c-4f93-a3bd-2f2e6a1b6c01"
PROJECT_NAME = "NeuroDev Measurement Benchmark"

# Tracks only session IDs created by this adapter process.
_TEST_SESSIONS: set[str] = set()

response_llm = ChatGroq(
    api_key=settings.GROQ_API_KEY,
    model=settings.GROQ_RESPONSE_MODEL,
    temperature=settings.GROQ_TEMPERATURE,
    max_tokens=512,
)


def _connect():
    return psycopg.connect(
        settings.POSTGRES_URL,
        connect_timeout=settings.POSTGRES_CONNECT_TIMEOUT,
    )


def prepare_benchmark() -> None:
    """Create the isolated benchmark project if it does not exist."""
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO projects (id, name, description)
                VALUES (%s, %s, %s)
                ON CONFLICT (id) DO NOTHING
                """,
                (
                    PROJECT_ID,
                    PROJECT_NAME,
                    "Dedicated project for NeuroDev measurement experiments.",
                ),
            )
        conn.commit()


def seed_memory(record: dict[str, Any]) -> None:
    """Seed a curated memory through the real local BGE-M3 memory service."""
    prepare_benchmark()

    external_id = record["memory_id"]

    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id FROM memories
                WHERE project_id = %s
                  AND metadata->>'benchmark_memory_id' = %s
                LIMIT 1
                """,
                (PROJECT_ID, external_id),
            )
            if cur.fetchone():
                return

    memory_service.save_memory(
        project_id=PROJECT_ID,
        content=record["text"],
        memory_type="benchmark",
        metadata={
            "benchmark_memory_id": external_id,
            "topic": record.get("topic", ""),
            "source": record.get("source", "measurement dataset"),
            "ground_truth_group": record.get("ground_truth_group", ""),
        },
    )


def seed_dataset(records: list[dict[str, Any]]) -> None:
    prepare_benchmark()
    for record in records:
        seed_memory(record)


def _external_id(item: dict[str, Any]) -> str | None:
    metadata = item.get("metadata") or {}
    if isinstance(metadata, str):
        import json
        metadata = json.loads(metadata)
    return metadata.get("benchmark_memory_id")


def search_keyword(query: str, k: int) -> list[str]:
    """Rank memories by the number of matched query terms."""
    prepare_benchmark()

    terms = list(dict.fromkeys(
        t.strip(".,?!:;()[]{}").lower()
        for t in query.split()
    ))
    terms = [t for t in terms if len(t) > 2]

    if not terms:
        return []

    score = " + ".join(
        ["CASE WHEN content ILIKE %s THEN 1 ELSE 0 END"] * len(terms)
    )
    conditions = " OR ".join(
        ["content ILIKE %s"] * len(terms)
    )
    patterns = [f"%{t}%" for t in terms]

    sql = """
        SELECT metadata->>'benchmark_memory_id' AS external_id,
               ({score}) AS score
        FROM memories
        WHERE project_id = %s
          AND ({conditions})
          AND metadata ? 'benchmark_memory_id'
        ORDER BY score DESC, external_id
        LIMIT %s
    """.format(score=score, conditions=conditions)

    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql,
                (*patterns, PROJECT_ID, *patterns, k),
            )
            return [row[0] for row in cur.fetchall() if row[0]]

def search_vector(query: str, k: int) -> list[str]:
    """Use NeuroDev's real BGE-M3 + pgvector semantic retrieval."""
    prepare_benchmark()
    results = memory_service.search_semantic_memory(
        project_id=PROJECT_ID,
        query=query,
        limit=k,
    )
    return [
        external_id
        for item in results
        if (external_id := _external_id(item)) is not None
    ]


def _store_test_fact(text: str, session_id: str) -> None:
    """Persist a cross-session test fact through NeuroDev's real memory service."""
    memory_service.save_memory(
        project_id=PROJECT_ID,
        content=text,
        memory_type="benchmark_cross_session",
        metadata={
            "source": "cross_session_measurement",
            "session_id": session_id,
        },
    )


def clear_redis() -> None:
    """Delete only Redis session keys created by this benchmark process."""
    for session_id in list(_TEST_SESSIONS):
        memory_service.clear_session(session_id)
        _TEST_SESSIONS.discard(session_id)


def new_session() -> str:
    session_id = str(uuid.uuid4())
    _TEST_SESSIONS.add(session_id)
    return session_id


def _invoke_workflow(session_id: str, question: str) -> str:
    memory_service.save_session_message(session_id, "user", question)

    result = neurodev_workflow.invoke(
        {
            "question": question,
            "session_id": session_id,
            "project_id": PROJECT_ID,
            "images": [],
            "documents": [],
        },
        config={"configurable": {"thread_id": session_id}},
    )

    answer = result.get("final_response", "No response generated.")
    memory_service.save_session_message(session_id, "assistant", answer)
    return str(answer)


def tell_neurodev(session_id: str, text: str) -> str:
    """
    Store the test fact through the actual memory service, then submit it
    through the actual NeuroDev workflow.
    """
    _store_test_fact(text, session_id)
    return _invoke_workflow(session_id, text)


def ask_neurodev(session_id: str, question: str) -> str:
    return _invoke_workflow(session_id, question)


def _groq_answer(prompt: str) -> str:
    result = response_llm.invoke([HumanMessage(content=prompt)])
    return str(result.content)


def ask_stateless(question: str) -> str:
    return _groq_answer(
        "Answer the question directly. Do not assume access to stored project "
        f"memory.\n\nQuestion: {question}"
    )


def ask_keyword_baseline(question: str, relevant_memory_text: str) -> str:
    """Use the same Groq response model with keyword-retrieved memory context."""
    ids = [item.strip() for item in relevant_memory_text.splitlines() if item.strip()]
    memories = []

    if ids:
        with _connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT content
                    FROM memories
                    WHERE project_id = %s
                      AND metadata->>'benchmark_memory_id' = ANY(%s)
                    """,
                    (PROJECT_ID, ids),
                )
                memories = [row[0] for row in cur.fetchall()]

    context = "\n".join(memories) if memories else "No matching memories found."

    return _groq_answer(
        "Answer the question using the supplied retrieved memories when relevant. "
        "Do not invent facts.\n\n"
        f"Retrieved memories:\n{context}\n\nQuestion: {question}"
    )


def timed_redis_read(session_id: str) -> Any:
    return memory_service.get_session_messages(session_id, limit=10)


def timed_postgres_query(query: str) -> Any:
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, content, memory_type
                FROM memories
                WHERE project_id = %s
                ORDER BY created_at DESC
                LIMIT 10
                """,
                (PROJECT_ID,),
            )
            return cur.fetchall()


def timed_query_embedding(query: str) -> list[float]:
    return memory_service.generate_embedding(query)


def timed_vector_search(vector: list[float], k: int) -> Any:
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, content,
                       1 - (embedding <=> %s::vector) AS similarity
                FROM memories
                WHERE project_id = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (vector, PROJECT_ID, vector, k),
            )
            return cur.fetchall()


def timed_llm_call(prompt: str) -> str:
    return _groq_answer(prompt)


def timed_end_to_end(session_id: str, query: str) -> str:
    return _invoke_workflow(session_id, query)
