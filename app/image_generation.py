
from __future__ import annotations

import base64
import logging
import os
import re
import tempfile
import uuid
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image, UnidentifiedImageError

from app.config import settings
from app.web_search import is_safe_web_query


logger = logging.getLogger(__name__)

MODEL = "@cf/black-forest-labs/flux-1-schnell"
MAX_GENERATED_IMAGE_BYTES = 12_000_000
CLOUDFLARE_TIMEOUT = httpx.Timeout(180.0, connect=15.0)

_IMAGE_ACTION_WORDS = re.compile(
    r"\b(?:generate|create|draw|paint|illustrate|make)\b",
    re.IGNORECASE,
)

_IMAGE_GENERATION_REQUEST = re.compile(
    r"\b(?:can|could|would|will)\s+(?:you|u)\s+(?:(?:please|pls|plz)\s+)?"
    r"(?:draw|paint|illustrate)\s+\w+"
    r"|\b(?:can|could|would|will)\s+(?:you|u)\s+(?:(?:please|pls|plz)\s+)?"
    r"(?:generate|create|draw|paint|illustrate|make)\b"
    r"(?:\s+\w+){0,5}\s+\b(?:image|picture|photo|illustration|drawing|"
    r"artwork|portrait|logo|icon|avatar|wallpaper|poster|diagram|"
    r"infographic|sketch|cartoon|graphic|visual)\b"
    r"|\bI\s+(?:want|need)\s+(?:you\s+to\s+)?"
    r"(?:generate|create|draw|paint|illustrate|make)\b"
    r"(?:\s+\w+){0,5}\s+\b(?:image|picture|photo|illustration|drawing|"
    r"artwork|portrait|logo|icon|avatar|wallpaper|poster|diagram|"
    r"infographic|sketch|cartoon|graphic|visual)\b"
    r"|\A\s*(?:(?:please|pls|plz)\s+)?"
    r"(?:generate|create|draw|paint|illustrate|make)\b"
    r"(?:\s+\w+){0,5}\s+\b(?:image|picture|photo|illustration|drawing|"
    r"artwork|portrait|logo|icon|avatar|wallpaper|poster|diagram|"
    r"infographic|sketch|cartoon|graphic|visual)\b"
    r"|\A\s*(?:(?:please|pls|plz)\s+)?(?:draw|paint|illustrate)\s+"
    r"(?:me\s+)?(?:a|an|the)?\s+\w+",
    re.IGNORECASE,
)


class ImageGenerationUnavailable(RuntimeError):
    pass


def is_image_generation_request(question: str) -> bool:
    return bool(_IMAGE_GENERATION_REQUEST.search(question))


def is_safe_image_prompt(prompt: str) -> bool:
    return is_safe_web_query(_IMAGE_ACTION_WORDS.sub(" ", prompt))


def generated_image_directory() -> Path:
    data_directory = Path(
        os.getenv("NEURODEV_DATA_DIR", str(Path.home() / ".neurodev"))
    ).expanduser()
    return data_directory / "generated-images"


def generated_image_path(image_id: str) -> Path | None:
    if not re.fullmatch(r"[a-f0-9]{32}", image_id):
        return None
    return generated_image_directory() / f"{image_id}.webp"


def _convert_base64_to_webp(encoded_image: str) -> bytes:
    try:
        image_bytes = base64.b64decode(encoded_image, validate=True)

        if not image_bytes:
            raise ValueError("Empty image")

        if len(image_bytes) > MAX_GENERATED_IMAGE_BYTES:
            raise ImageGenerationUnavailable(
                "The generated image was too large to save."
            )

        with Image.open(BytesIO(image_bytes)) as source:
            source.load()
            converted = source.convert("RGB")

            output = BytesIO()
            converted.save(output, format="WEBP", quality=80, method=6)
            webp_bytes = output.getvalue()

        if len(webp_bytes) > MAX_GENERATED_IMAGE_BYTES:
            raise ImageGenerationUnavailable(
                "The generated image was too large to save."
            )

        return webp_bytes

    except ImageGenerationUnavailable:
        raise
    except (ValueError, OSError, UnidentifiedImageError) as exc:
        raise ImageGenerationUnavailable(
            "Cloudflare returned an invalid image. Please try again."
        ) from exc


def _cloudflare_error_message(
    status: int | None,
    details: str = "",
) -> str:
    if status in (401, 403):
        return (
            "Cloudflare rejected the API token. Check your "
            "CLOUDFLARE_API_TOKEN and Workers AI permissions."
        )

    if status == 429:
        return (
            "Cloudflare is rate-limiting image generation. "
            "Wait a while and try again."
        )

    if status == 402:
        return (
            "Cloudflare could not process the request because of "
            "an account billing or usage-limit issue."
        )

    if status is not None and status >= 500:
        return (
            "Cloudflare image generation is temporarily unavailable. "
            "Please try again later."
        )

    logger.warning("Cloudflare image generation error: %s", details[:500])

    return (
        f"Cloudflare rejected the image request (HTTP {status}). "
        "Check the provider configuration and try again."
    )


def _generate_cloudflare_image(prompt: str) -> bytes:
    account_id = settings.CLOUDFLARE_ACCOUNT_ID.strip()
    api_token = settings.CLOUDFLARE_API_TOKEN.strip()

    if not account_id or not api_token:
        raise ImageGenerationUnavailable(
            "Image generation is not configured. Set "
            "CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN."
        )

    url = (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{account_id}/ai/run/{MODEL}"
    )

    try:
        response = httpx.post(
            url,
            headers={
                "Authorization": f"Bearer {api_token}",
                "Content-Type": "application/json",
            },
            json={
                "prompt": (
                    "Create one original image that fulfills this request: "
                    f"{prompt}"
                ),
                "steps": 4,
            },
            timeout=CLOUDFLARE_TIMEOUT,
        )

        if not response.is_success:
            raise ImageGenerationUnavailable(
                _cloudflare_error_message(
                    response.status_code,
                    response.text,
                )
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise ImageGenerationUnavailable(
                "Cloudflare returned an invalid response."
            ) from exc

        if not payload.get("success", False):
            errors = payload.get("errors", [])
            details = "; ".join(
                str(item.get("message", "Unknown provider error"))
                for item in errors
                if isinstance(item, dict)
            )
            raise ImageGenerationUnavailable(
                _cloudflare_error_message(None, details)
            )

        result = payload.get("result") or {}
        encoded_image = result.get("image")

        if not isinstance(encoded_image, str) or not encoded_image:
            raise ImageGenerationUnavailable(
                "Cloudflare returned no image. Please try again."
            )

        return _convert_base64_to_webp(encoded_image)

    except ImageGenerationUnavailable:
        raise
    except httpx.TimeoutException as exc:
        logger.warning("Cloudflare image generation timed out.")
        raise ImageGenerationUnavailable(
            "Cloudflare image generation timed out. Please try again."
        ) from exc
    except httpx.HTTPError as exc:
        logger.warning(
            "Cloudflare connection failed (%s).",
            type(exc).__name__,
        )
        raise ImageGenerationUnavailable(
            "Could not connect to Cloudflare. Check the server's "
            "internet connection and try again."
        ) from exc


def generate_image(question: str) -> str:
    prompt = question.strip()

    if not prompt or not is_safe_image_prompt(prompt):
        raise ImageGenerationUnavailable(
            "Remove code-like or potentially sensitive text from the image "
            "request, then try again."
        )

    image = _generate_cloudflare_image(prompt)

    image_id = uuid.uuid4().hex
    directory = generated_image_directory()
    destination = directory / f"{image_id}.webp"
    temporary_path: Path | None = None

    try:
        directory.mkdir(parents=True, exist_ok=True)

        with tempfile.NamedTemporaryFile(
            dir=directory,
            prefix=f".{image_id}-",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(image)

        os.replace(temporary_path, destination)

    except OSError as exc:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                logger.warning(
                    "Could not remove a partial generated image file."
                )

        logger.warning(
            "Could not save a generated image (%s).",
            type(exc).__name__,
        )

        raise ImageGenerationUnavailable(
            "The generated image could not be saved. Please try again."
        ) from exc

    return f"/generated-images/{image_id}.webp"
