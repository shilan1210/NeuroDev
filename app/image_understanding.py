import base64
import io

import httpx
from PIL import Image, UnidentifiedImageError

from app.config import settings


VISION_MODEL = "@cf/meta/llama-3.2-11b-vision-instruct"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP"}


class ImageUnderstandingUnavailable(RuntimeError):
    pass


def analyze_uploaded_image(
    image_bytes: bytes,
    mime_type: str,
    question: str,
) -> str:
    """
    Validate an uploaded image and analyze it using Cloudflare Vision.
    """

    if not image_bytes:
        raise ValueError("Uploaded image is empty.")

    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("Image must not exceed 5 MB.")

    if mime_type not in {
        "image/png",
        "image/jpeg",
        "image/webp",
    }:
        raise ValueError("Only PNG, JPEG and WebP images are supported.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            if image.format not in ALLOWED_FORMATS:
                raise ValueError("Unsupported image format.")

            if image.width * image.height > 20_000_000:
                raise ValueError("Image dimensions are too large.")

            image.load()
            image = image.convert("RGB")

            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=85)

    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Uploaded file is not a valid image.") from exc

    encoded_image = base64.b64encode(buffer.getvalue()).decode("ascii")

    prompt = (
        "Analyze the uploaded image carefully and answer the user's "
        "question using only information visible in the image. "
        "If something is unclear, say so.\n\n"
        f"User question: {question}"
    )

    url = (
        f"https://api.cloudflare.com/client/v4/accounts/"
        f"{settings.CLOUDFLARE_ACCOUNT_ID}/ai/run/{VISION_MODEL}"
    )

    try:
        response = httpx.post(
            url,
            headers={
                "Authorization": f"Bearer {settings.CLOUDFLARE_API_TOKEN}",
                "Content-Type": "application/json",
            },
            json={
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "image": f"data:image/jpeg;base64,{encoded_image}",
                "max_tokens": 512,
            },
            timeout=60.0,
        )
        response.raise_for_status()
        result = response.json()

    except (httpx.HTTPError, ValueError) as exc:
        raise ImageUnderstandingUnavailable(
            "Cloudflare image analysis failed."
        ) from exc

    if not isinstance(result, dict) or not result.get("success"):
        raise ImageUnderstandingUnavailable(
            "Cloudflare could not analyze the uploaded image."
        )

    result_data = result.get("result")

    if not isinstance(result_data, dict):
        raise ImageUnderstandingUnavailable(
            "Cloudflare returned an invalid response."
        )

    description = result_data.get("response", "")
    
    if not isinstance(description, str) or not description.strip():
        raise ImageUnderstandingUnavailable(
            "Cloudflare returned an empty image description."
        )

    return description.strip()

