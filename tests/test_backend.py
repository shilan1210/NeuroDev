import pytest
from unittest.mock import MagicMock, patch
from app.memory import MemoryService
from fastapi.testclient import TestClient
from app.agents import memory_agent
from app.main import app
from app.reasoning import ReasoningService


client = TestClient(app)

def test_initialize_database_fails_when_postgres_unavailable():
    from app.main import initialize_database

    with patch(
        "app.main.psycopg.connect",
        side_effect=Exception("PostgreSQL unavailable"),
    ):
        with pytest.raises(
            Exception,
            match="PostgreSQL unavailable",
        ):
            initialize_database()

# ============================================================
# API tests
# ============================================================

def test_memory_agent_does_not_duplicate_previous_decision():
    state = {
        "project_id": "test-project",
        "session_id": "test-session",
        "question": "Change database architecture",
        "new_decision": "Use MongoDB",
        "new_decision_reason": "Document storage",
        "previous_decision": "Use PostgreSQL",
        "previous_decision_reason": "Relational storage",
        "final_decision": "Use PostgreSQL",
        "final_decision_reason": "Relational storage",
        "user_decision": "keep_previous",
    }

    with (
        patch(
            "app.agents.memory_service.save_memory",
            return_value="memory-123",
        ) as mock_memory,
        patch(
            "app.agents.memory_service.save_decision",
        ) as mock_decision,
    ):
        result = memory_agent(state)

    assert result["memory_saved"] is True

    mock_memory.assert_called_once()
    mock_decision.assert_not_called()

def test_root():
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "<html" in response.text.lower()
    assert "NeuroDev" in response.text


def test_health():
    with (
        patch("app.main.memory_service.redis.ping"),
        patch("app.main.psycopg.connect"),
    ):
        response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert data["service"] == "NeuroDev"


def test_create_project():
    mock_connection = MagicMock()
    mock_cursor = MagicMock()

    mock_connection.__enter__.return_value = mock_connection
    mock_connection.cursor.return_value.__enter__.return_value = mock_cursor

    with patch(
        "app.main.psycopg.connect",
        return_value=mock_connection,
    ):
        response = client.post(
            "/projects",
            json={
                "name": "Test Project",
                "description": "NeuroDev test project",
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert "project_id" in data
    assert data["name"] == "Test Project"
    assert data["description"] == "NeuroDev test project"

    mock_cursor.execute.assert_called_once()


# ============================================================
# Reasoning tests
# ============================================================


def test_same_decision_is_consistent():
    reasoning = ReasoningService()

    result = reasoning.compare_decisions(
        new_decision="Use PostgreSQL",
        new_reason="Need relational storage",
        previous_decision="Use PostgreSQL",
        previous_reason="Project data is relational",
    )

    assert result["conflict_detected"] is False
    assert result["conflict_type"] == "consistent"


def test_direct_conflict_is_detected():
    reasoning = ReasoningService()

    result = reasoning.compare_decisions(
        new_decision="Use MongoDB",
        new_reason="Prefer document storage",
        previous_decision="Use PostgreSQL",
        previous_reason="Need relational storage",
    )

    assert result["conflict_detected"] is True
    assert result["conflict_type"] == "direct_contradiction"


def test_unrelated_decisions_do_not_conflict():
    reasoning = ReasoningService()

    result = reasoning.compare_decisions(
        new_decision="Use Redis for sessions",
        new_reason="Need fast temporary storage",
        previous_decision="Use PostgreSQL",
        previous_reason="Need relational project data",
    )

    assert result["conflict_detected"] is False


def test_confidence_for_developer_decision():
    reasoning = ReasoningService()

    confidence = reasoning.calculate_confidence(
        similarity=1.0,
        source="developer",
        previous_confidence=1.0,
    )

    assert confidence == 1.0


def test_high_confidence_conflict_requires_user():
    reasoning = ReasoningService()

    comparison = {
        "conflict_detected": True,
        "conflict_type": "direct_contradiction",
        "similarity": 0.8,
    }

    result = reasoning.evaluate_conflict(
        comparison=comparison,
        previous_confidence=0.95,
    )

    assert result["requires_user_decision"] is True
    assert result["severity"] == "high"


def test_low_confidence_conflict_does_not_require_user():
    reasoning = ReasoningService()

    comparison = {
        "conflict_detected": True,
        "conflict_type": "direct_contradiction",
        "similarity": 0.8,
    }

    result = reasoning.evaluate_conflict(
        comparison=comparison,
        previous_confidence=0.40,
    )

    assert result["requires_user_decision"] is False


# ============================================================
# Decision resolution tests
# ============================================================


def test_resolve_decision():
    reasoning = ReasoningService()

    result = reasoning.resolve_decision(
        user_decision="accept_new",
        new_decision="Use PostgreSQL",
        previous_decision="Use SQLite",
        reason="The project needs relational data.",
    )

    assert result["resolved"] is True
    assert result["user_decision"] == "accept_new"
    assert result["final_decision"] == "Use PostgreSQL"
    assert result["reason"] == "The project needs relational data."

def test_resolve_keep_previous_decision():
    reasoning = ReasoningService()

    result = reasoning.resolve_decision(
        user_decision="keep_previous",
        new_decision="Use MongoDB",
        previous_decision="Use PostgreSQL",
        reason="Keep the existing architecture.",
    )

    assert result["resolved"] is True
    assert result["user_decision"] == "keep_previous"
    assert result["final_decision"] == "Use PostgreSQL"
    assert result["reason"] == "Keep the existing architecture."

def test_save_semantic_memory_returns_existing_memory():
    service = MemoryService()

    existing_id = "existing-memory-123"

    with (
        patch("app.memory.psycopg.connect") as mock_connect,
        patch.object(service, "generate_embedding") as mock_embedding,
    ):
        mock_conn = mock_connect.return_value.__enter__.return_value
        mock_cursor = mock_conn.cursor.return_value.__enter__.return_value
        mock_cursor.fetchone.return_value = (existing_id,)

        result = service.save_semantic_memory(
            project_id="test-project",
            content="Use PostgreSQL",
            memory_type="decision",
        )

    assert result == existing_id
    mock_embedding.assert_not_called()

    executed_sql = mock_cursor.execute.call_args[0][0]
    assert "SELECT id" in executed_sql
    assert "INSERT INTO memories" not in executed_sql


def test_resolve_decision_rejects_invalid_choice():
    reasoning = ReasoningService()

    with pytest.raises(ValueError):
        reasoning.resolve_decision(
            user_decision="invalid_choice",
            new_decision="Use PostgreSQL",
            previous_decision="Use SQLite",
        )
