from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import pytest
from fastapi.testclient import TestClient
from replicate.exceptions import ReplicateError

from app.agents import decision_extraction_agent, response_agent, retrieval_agent
from app.config import settings
from app.image_generation import (
    ImageGenerationUnavailable,
    generate_image,
    generated_image_path,
    is_image_generation_request,
    is_safe_image_prompt,
)
from app.main import app, require_account


client = TestClient(app)
WEBP_DATA = b"RIFF\x10\x00\x00\x00WEBPfake-image-data"


@pytest.mark.parametrize(
    "question",
    [
        "Can u generate any image for me?",
        "Please create a diagram of the solar system.",
        "pls draw an image of tiger",
        "Draw a cat.",
        "I want you to make an avatar.",
    ],
)
def test_image_generation_intent(question):
    assert is_image_generation_request(question)
    assert is_safe_image_prompt(question)


@pytest.mark.parametrize(
    "question",
    [
        "Show me images of the UEM campus.",
        "How do I create a new image file in Python?",
        "What is image generation?",
    ],
)
def test_non_generation_questions_do_not_trigger_image_generation(question):
    assert not is_image_generation_request(question)


def test_generate_image_saves_one_safe_webp_and_returns_stable_app_url(tmp_path):
    output = SimpleNamespace(read=lambda: WEBP_DATA)
    provider = MagicMock()
    provider.run.return_value = [output]
    with (
        patch.object(settings, "REPLICATE_API_TOKEN", " test-token "),
        patch("app.image_generation.replicate.Client", return_value=provider) as client_factory,
        patch("app.image_generation.generated_image_directory", return_value=tmp_path),
    ):
        image_url = generate_image("Create a watercolor image of a red fox.")
        image_id = image_url.rsplit("/", 1)[-1].removesuffix(".webp")
        image_path = generated_image_path(image_id)
    assert image_url == f"/generated-images/{image_id}.webp"
    assert image_path is not None
    assert image_path.read_bytes() == WEBP_DATA
    client_factory.assert_called_once_with(api_token="test-token")
    provider.run.assert_called_once()
    model, kwargs = provider.run.call_args.args[0], provider.run.call_args.kwargs
    assert model == "black-forest-labs/flux-schnell"
    assert kwargs["input"]["num_outputs"] == 1
    assert kwargs["input"]["output_format"] == "webp"
    assert kwargs["input"]["disable_safety_checker"] is False
    assert "red fox" in kwargs["input"]["prompt"]


def test_generate_image_rejects_code_like_prompt_before_provider_call():
    with (
        patch.object(settings, "REPLICATE_API_TOKEN", "test-token"),
        patch("app.image_generation.replicate.Client") as client_factory,
        pytest.raises(ImageGenerationUnavailable, match="code-like"),
    ):
        generate_image("Generate an image using this code: def expose_secret(): pass")

    client_factory.assert_not_called()


def test_generate_image_reports_empty_provider_output():
    provider = MagicMock()
    provider.run.return_value = []
    with (
        patch.object(settings, "REPLICATE_API_TOKEN", "test-token"),
        patch("app.image_generation.replicate.Client", return_value=provider),
        pytest.raises(ImageGenerationUnavailable, match="returned no image"),
    ):
        generate_image("Generate an image of a red fox.")


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (401, "Replicate rejected the API token"),
        (402, "billing or credit issue"),
        (429, "rate-limiting"),
    ],
)
def test_generate_image_reports_actionable_replicate_errors(status, message):
    provider = MagicMock()
    provider.run.side_effect = ReplicateError(status=status)
    with (
        patch.object(settings, "REPLICATE_API_TOKEN", "test-token"),
        patch("app.image_generation.replicate.Client", return_value=provider),
        pytest.raises(ImageGenerationUnavailable, match=message),
    ):
        generate_image("Generate an image of a red fox.")


def test_retrieval_agent_skips_web_search_for_image_generation():
    with (
        patch("app.agents.memory_service.retrieve_relevant_memory") as retrieve_memory,
        patch("app.agents.search_web") as search,
    ):
        state = retrieval_agent({
            "question": "Can you generate an image of a red fox?",
            "session_id": "image-generation-test",
            "project_id": "project-test",
        })

    search.assert_not_called()
    retrieve_memory.assert_not_called()
    assert state["web_sources"] == []
    assert state["web_images"] == []


def test_image_generation_skips_decision_extraction():
    with patch("app.agents.llm") as model:
        result = decision_extraction_agent({
            "question": "Can you generate an image of a red fox?",
        })

    model.invoke.assert_not_called()
    assert "new_decision" not in result


def test_response_agent_returns_generated_image_card():
    with patch(
        "app.agents.generate_image",
        return_value="/generated-images/0123456789abcdef0123456789abcdef.webp",
    ) as generate:
        response = response_agent({
            "question": "Can you generate an image of a red fox?",
            "images": [],
            "documents": [],
        })

    generate.assert_called_once_with("Can you generate an image of a red fox?")
    assert response["final_response"] == "I generated an image based on your request."
    assert response["web_images"][0]["image_url"] == (
        "/generated-images/0123456789abcdef0123456789abcdef.webp"
    )


def test_response_agent_does_not_send_attachments_to_image_provider():
    with patch("app.agents.generate_image") as generate:
        response = response_agent({
            "question": "Can you generate an image of this?",
            "images": ["data:image/jpeg;base64,private-image"],
            "documents": [],
        })

    generate.assert_not_called()
    assert "text description only" in response["final_response"]


def test_generated_image_route_serves_only_valid_local_image_ids(tmp_path):
    image_id = "0123456789abcdef0123456789abcdef"
    image_directory = tmp_path / "generated-images"
    image_directory.mkdir()
    (image_directory / f"{image_id}.webp").write_bytes(WEBP_DATA)
    with patch(
        "app.image_generation.generated_image_directory",
        return_value=image_directory,
    ):
        response = client.get(f"/generated-images/{image_id}.webp")
        missing = client.get("/generated-images/not-a-valid-id.webp")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/webp"
    assert response.content == WEBP_DATA
    assert missing.status_code == 404


def test_chat_surfaces_image_provider_failures():
    workflow = MagicMock()
    workflow.invoke.side_effect = ImageGenerationUnavailable(
        "Image generation is temporarily unavailable. Please try again."
    )
    with (
        patch.dict(
            app.dependency_overrides,
            {require_account: lambda: {"id": "test", "name": "Test", "email": "test@example.com"}},
        ),
        patch("app.main.neurodev_workflow", workflow),
        patch("app.main.memory_service.save_session_message"),
    ):
        response = client.post(
            "/chat",
            json={
                "question": "Generate an image of a red fox.",
                "session_id": "image-generation-failure-test",
                "project_id": "project-test",
            },
        )

    assert response.status_code == 502
    assert "temporarily unavailable" in response.json()["detail"]
