
import base64
from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.image_understanding import (
    ImageUnderstandingUnavailable,
    MAX_UPLOAD_BYTES,
    analyze_uploaded_image,
)
from app.main import app


client = TestClient(app)


def make_test_image():
    image = Image.new("RGB", (32, 32), color="blue")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_analyze_uploaded_image_success():
    response = MagicMock()
    response.json.return_value = {
        "success": True,
        "result": {"response": "The image contains a blue square."},
    }

    with (
        patch(
            "app.image_understanding.settings.CLOUDFLARE_ACCOUNT_ID",
            "test-account",
        ),
        patch(
            "app.image_understanding.settings.CLOUDFLARE_API_TOKEN",
            "test-token",
        ),
        patch(
            "app.image_understanding.httpx.post",
            return_value=response,
        ) as post,
    ):
        result = analyze_uploaded_image(
            image_bytes=make_test_image(),
            mime_type="image/png",
            question="What is in this image?",
        )

    assert result == "The image contains a blue square."
    post.assert_called_once()

    request = post.call_args
    assert "test-account" in request.args[0]
    assert request.kwargs["headers"]["Authorization"] == "Bearer test-token"
    assert request.kwargs["json"]["image"].startswith(
        "data:image/jpeg;base64,"
    )


@pytest.mark.parametrize(
    ("image_bytes", "mime_type", "expected_message"),
    [
        (b"", "image/png", "empty"),
        (b"not-an-image", "image/png", "not a valid image"),
        (make_test_image(), "image/gif", "Only PNG"),
        (b"x" * (MAX_UPLOAD_BYTES + 1), "image/png", "5 MB"),
    ],
)
def test_analyze_uploaded_image_rejects_invalid_uploads(
    image_bytes,
    mime_type,
    expected_message,
):
    with pytest.raises(ValueError, match=expected_message):
        analyze_uploaded_image(
            image_bytes=image_bytes,
            mime_type=mime_type,
            question="Describe this image.",
        )


def test_analyze_uploaded_image_rejects_failed_provider_response():
    response = MagicMock()
    response.json.return_value = {
        "success": False,
        "errors": ["Provider failure"],
    }

    with (
        patch(
            "app.image_understanding.settings.CLOUDFLARE_ACCOUNT_ID",
            "test-account",
        ),
        patch(
            "app.image_understanding.settings.CLOUDFLARE_API_TOKEN",
            "test-token",
        ),
        patch(
            "app.image_understanding.httpx.post",
            return_value=response,
        ),
        pytest.raises(
            ImageUnderstandingUnavailable,
            match="could not analyze",
        ),
    ):
        analyze_uploaded_image(
            image_bytes=make_test_image(),
            mime_type="image/png",
            question="Describe this image.",
        )


def test_chat_with_image_success():
    workflow = MagicMock()
    workflow.invoke.return_value = {
        "final_response": "The image shows a blue square.",
    }

    with (
        patch(
            "app.main.analyze_uploaded_image",
            return_value="A blue square.",
        ),
        patch(
            "app.main.memory_service.save_session_message",
        ),
        patch.object(
            app.state,
            "neurodev_workflow",
            workflow,
            create=True,
        ),
    ):
        response = client.post(
            "/chat/image",
            data={
                "question": "What is in this image?",
                "session_id": "image-test-session",
                "project_id": "image-test-project",
            },
            files={
                "image": (
                    "blue.png",
                    make_test_image(),
                    "image/png",
                ),
            },
        )

    assert response.status_code == 200
    assert response.json()["response"] == "The image shows a blue square."

    workflow.invoke.assert_called_once()
    state = workflow.invoke.call_args.args[0]
    assert state["image_context"] == "A blue square."


def test_chat_with_image_rejects_invalid_image():
    with (
        patch(
            "app.main.analyze_uploaded_image",
            side_effect=ValueError("Uploaded file is not a valid image."),
        ),
        patch("app.main.memory_service.save_session_message"),
    ):
        response = client.post(
            "/chat/image",
            data={
                "question": "Describe this.",
                "session_id": "invalid-image-session",
                "project_id": "test-project",
            },
            files={
                "image": (
                    "invalid.png",
                    b"not-an-image",
                    "image/png",
                ),
            },
        )

    assert response.status_code == 400
    assert "not a valid image" in response.json()["detail"]


def test_chat_with_multiple_images_success():
    workflow = MagicMock()
    workflow.invoke.return_value = {
        "final_response": "Both images were analyzed.",
    }

    with (
        patch(
            "app.main.analyze_uploaded_image",
            side_effect=["First image.", "Second image."],
        ) as analyzer,
        patch("app.main.memory_service.save_session_message"),
        patch.object(
            app.state,
            "neurodev_workflow",
            workflow,
            create=True,
        ),
    ):
        response = client.post(
            "/chat/image",
            data={
                "question": "Compare these images.",
                "session_id": "multi-image-session",
                "project_id": "test-project",
            },
            files=[
                ("images", ("first.png", make_test_image(), "image/png")),
                ("images", ("second.png", make_test_image(), "image/png")),
            ],
        )

    assert response.status_code == 200
    assert response.json()["response"] == "Both images were analyzed."
    assert analyzer.call_count == 2

    state = workflow.invoke.call_args.args[0]
    assert len(state["images"]) == 2
    assert state["image_descriptions"] == [
        "First image.",
        "Second image.",
    ]


def test_chat_with_image_rejects_more_than_three_images():
    with patch("app.main.analyze_uploaded_image") as analyzer:
        response = client.post(
            "/chat/image",
            data={
                "question": "Analyze these images.",
                "session_id": "too-many-images",
                "project_id": "test-project",
            },
            files=[
                ("images", (f"{i}.png", make_test_image(), "image/png"))
                for i in range(4)
            ],
        )

    assert response.status_code == 400
    assert "maximum of 3 images" in response.json()["detail"]
    analyzer.assert_not_called()


def test_chat_with_pdf_success():
    workflow = MagicMock()
    workflow.invoke.return_value = {
        "final_response": "The PDF describes database architecture.",
    }

    page = MagicMock()
    page.extract_text.return_value = (
        "PostgreSQL is the primary database."
    )

    reader = MagicMock()
    reader.pages = [page]
    reader.is_encrypted = False

    with (
        patch("app.main.PdfReader", return_value=reader),
        patch("app.main.memory_service.save_session_message"),
        patch.object(
            app.state,
            "neurodev_workflow",
            workflow,
            create=True,
        ),
    ):
        response = client.post(
            "/chat/image",
            data={
                "question": "Summarize this PDF.",
                "session_id": "pdf-test-session",
                "project_id": "test-project",
            },
            files=[
                (
                    "pdfs",
                    ("architecture.pdf", b"%PDF-test", "application/pdf"),
                ),
            ],
        )

    assert response.status_code == 200
    assert "database architecture" in response.json()["response"]

    state = workflow.invoke.call_args.args[0]
    assert "PostgreSQL is the primary database." in state["document_context"]



def test_chat_with_pdf_rejects_more_than_three_pdfs():
    with patch("app.main.PdfReader") as pdf_reader:
        response = client.post(
            "/chat/image",
            data={
                "question": "Summarize these documents.",
                "session_id": "too-many-pdfs",
                "project_id": "test-project",
            },
            files=[
                (
                    "pdfs",
                    (f"document{i}.pdf", b"%PDF-test", "application/pdf"),
                )
                for i in range(4)
            ],
        )

    assert response.status_code == 400
    assert "maximum of 3 PDFs" in response.json()["detail"]
    pdf_reader.assert_not_called()
