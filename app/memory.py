
from __future__ import annotations

import json
import uuid
import urllib.request
import urllib.error
from datetime import datetime, timezone
from typing import Any

import psycopg
import redis

from app.config import settings


class MemoryService:
    """
    NeuroDev's three-layer memory system.

    Layer 1: Redis
        Short-term session/conversation memory.

    Layer 2: PostgreSQL
        Structured long-term project knowledge, decisions,
        reasoning and provenance.

    Layer 3: pgvector
        Semantic long-term memory using BGE-M3 embeddings.
    """

    def __init__(self) -> None:
        # --------------------------------------------------
        # Layer 1: Redis
        # --------------------------------------------------
        self.redis = redis.from_url(
            settings.REDIS_URL,
            decode_responses=True,
        )

        # --------------------------------------------------
        # Layer 2 + 3: PostgreSQL / pgvector
        # --------------------------------------------------
        self.postgres_url = settings.POSTGRES_URL

        # --------------------------------------------------
        # Embedding Model
        # --------------------------------------------------
        self.embedding_model = settings.EMBEDDING_MODEL

    # ======================================================
    # REDIS - SHORT TERM MEMORY
    # ======================================================

    def save_session_message(
        self,
        session_id: str,
        role: str,
        content: str,
    ) -> None:
        """
        Store a recent conversation message in Redis.
        """

        key = f"neurodev:session:{session_id}"

        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        self.redis.rpush(key, json.dumps(message))

        self.redis.expire(
            key,
            settings.REDIS_TTL,
        )

    def get_session_messages(
        self,
        session_id: str,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """
        Retrieve recent conversational turns.
        """

        key = f"neurodev:session:{session_id}"

        messages = self.redis.lrange(
            key,
            max(0, -limit),
            -1,
        )

        return [
            json.loads(message)
            for message in messages
        ]

    def clear_session(
        self,
        session_id: str,
    ) -> None:
        """
        Delete temporary session memory.
        """

        self.redis.delete(
            f"neurodev:session:{session_id}"
        )

    # ======================================================
    # EMBEDDINGS - BGE-M3 / CLOUDFLARE WORKERS AI
    # ======================================================

    def generate_embedding(
        self,
        text: str,
    ) -> list[float]:
        """
        Generate a semantic embedding using Cloudflare Workers AI.
        """

        account_id = settings.CLOUDFLARE_ACCOUNT_ID
        api_token = settings.CLOUDFLARE_API_TOKEN

        url = (
            "https://api.cloudflare.com/client/v4/accounts/"
            f"{account_id}/ai/run/{self.embedding_model}"
        )

        payload = json.dumps({
            "text": [text],
        }).encode("utf-8")

        request = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Authorization": f"Bearer {api_token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(
                request,
                timeout=60,
            ) as response:
                result = json.loads(
                    response.read().decode("utf-8")
                )

        except urllib.error.HTTPError as error:
            error_body = error.read().decode(
                "utf-8",
                errors="replace",
            )

            raise RuntimeError(
                f"Cloudflare embedding request failed "
                f"(HTTP {error.code}): {error_body}"
            ) from error

        except urllib.error.URLError as error:
            raise RuntimeError(
                f"Could not connect to Cloudflare AI: "
                f"{error.reason}"
            ) from error

        if not result.get("success"):
            raise RuntimeError(
                f"Cloudflare embedding error: "
                f"{result.get('errors')}"
            )

        embedding_data = (
            result.get("result", {}).get("data")
        )

        if not embedding_data or not embedding_data[0]:
            raise ValueError(
                "Cloudflare returned an empty embedding."
            )

        embedding = [
            float(value)
            for value in embedding_data[0]
        ]

        if len(embedding) != settings.VECTOR_DIMENSION:
            raise ValueError(
                f"Expected {settings.VECTOR_DIMENSION} dimensions, "
                f"received {len(embedding)}."
            )

        return embedding

    # ======================================================
    # POSTGRESQL - STRUCTURED LONG TERM MEMORY
    # ======================================================

    def save_decision(
        self,
        project_id: str,
        decision: str,
        reason: str,
        source: str = "developer",
        confidence: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """
        Store a structured technical decision.
        """

        decision_id = str(uuid.uuid4())

        metadata = metadata or {}

        with psycopg.connect(self.postgres_url) as conn:
            with conn.cursor() as cursor:

                cursor.execute(
                    """
                    INSERT INTO decisions (
                        id,
                        project_id,
                        decision,
                        reason,
                        source,
                        confidence,
                        metadata,
                        created_at
                    )
                    VALUES (
                        %s, %s, %s, %s,
                        %s, %s, %s, %s
                    )
                    """,
                    (
                        decision_id,
                        project_id,
                        decision,
                        reason,
                        source,
                        confidence,
                        json.dumps(metadata),
                        datetime.now(timezone.utc),
                    ),
                )

            conn.commit()

        return decision_id

    def get_project_decisions(
        self,
        project_id: str,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """
        Retrieve structured decisions for a project.
        """

        with psycopg.connect(self.postgres_url) as conn:
            with conn.cursor() as cursor:

                cursor.execute(
                    """
                    SELECT
                        id,
                        project_id,
                        decision,
                        reason,
                        source,
                        confidence,
                        metadata,
                        created_at
                    FROM decisions
                    WHERE project_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (
                        project_id,
                        limit,
                    ),
                )

                rows = cursor.fetchall()

        return [
            {
                "id": row[0],
                "project_id": row[1],
                "decision": row[2],
                "reason": row[3],
                "source": row[4],
                "confidence": row[5],
                "metadata": row[6],
                "created_at": row[7],
            }
            for row in rows
        ]

    # ======================================================
    # PGVECTOR - SEMANTIC LONG TERM MEMORY
    # ======================================================

    def save_semantic_memory(
        self,
        project_id: str,
        content: str,
        memory_type: str = "general",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """
        Generate BGE-M3 embedding and store the memory
        in PostgreSQL/pgvector.
        """
        with psycopg.connect(self.postgres_url) as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT id
                    FROM memories
                    WHERE project_id = %s
                      AND content = %s
                      AND memory_type = %s
                    LIMIT 1
                    """,
                    (project_id, content, memory_type),
                )
                existing = cursor.fetchone()

        if existing:
            return str(existing[0])
        
        memory_id = str(uuid.uuid4())

        embedding = self.generate_embedding(content)

        metadata = metadata or {}

        with psycopg.connect(self.postgres_url) as conn:
            with conn.cursor() as cursor:

                cursor.execute(
                    """
                    INSERT INTO memories (
                        id,
                        project_id,
                        content,
                        memory_type,
                        embedding,
                        metadata,
                        created_at
                    )
                    VALUES (
                        %s, %s, %s, %s,
                        %s, %s, %s
                    )
                    """,
                    (
                        memory_id,
                        project_id,
                        content,
                        memory_type,
                        embedding,
                        json.dumps(metadata),
                        datetime.now(timezone.utc),
                    ),
                )

            conn.commit()

        return memory_id

    def search_semantic_memory(
        self,
        project_id: str,
        query: str,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Perform semantic similarity search using pgvector.
        """

        query_embedding = self.generate_embedding(query)

        with psycopg.connect(self.postgres_url) as conn:
            with conn.cursor() as cursor:

                cursor.execute(
                    """
                    SELECT
                        id,
                        content,
                        memory_type,
                        metadata,
                        created_at,
                        1 - (
                            embedding <=> %s::vector
                        ) AS similarity
                    FROM memories
                    WHERE project_id = %s
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (
                        query_embedding,
                        project_id,
                        query_embedding,
                        limit,
                    ),
                )

                rows = cursor.fetchall()

        return [
            {
                "id": row[0],
                "content": row[1],
                "memory_type": row[2],
                "metadata": row[3],
                "created_at": row[4],
                "similarity": float(row[5]),
            }
            for row in rows
        ]

    # ======================================================
    # HYBRID MEMORY RETRIEVAL
    # ======================================================

    def retrieve_relevant_memory(
        self,
        project_id: str,
        query: str,
        session_id: str | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        """
        Retrieve context from all three memory layers.
        """

        short_term = []

        if session_id:
            short_term = self.get_session_messages(
                session_id=session_id,
                limit=10,
            )

        decisions = self.get_project_decisions(
            project_id=project_id,
            limit=limit,
        )

        semantic = self.search_semantic_memory(
            project_id=project_id,
            query=query,
            limit=limit,
        )

        return {
            "short_term": short_term,
            "decisions": decisions,
            "semantic": semantic,
        }

    # ======================================================
    # SAVE COMPLETE PROJECT MEMORY
    # ======================================================

    def save_memory(
        self,
        project_id: str,
        content: str,
        memory_type: str = "general",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """
        Unified memory-writing method.

        Semantic knowledge goes to pgvector while
        structured decisions are stored separately in
        PostgreSQL.
        """

        return self.save_semantic_memory(
            project_id=project_id,
            content=content,
            memory_type=memory_type,
            metadata=metadata,
        )


# ============================================================
# Singleton Memory Service
# ============================================================

memory_service = MemoryService()

