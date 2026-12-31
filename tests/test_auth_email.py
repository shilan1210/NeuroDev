import base64
from unittest.mock import patch

import httpx
import pytest

from app import auth
from app.config import settings


@pytest.fixture
def gmail_settings(monkeypatch):
    monkeypatch.setattr(settings, "GMAIL_CLIENT_ID", "client-id")
    monkeypatch.setattr(settings, "GMAIL_CLIENT_SECRET", "client-secret")
    monkeypatch.setattr(settings, "GMAIL_REFRESH_TOKEN", "refresh-token")
    monkeypatch.setattr(settings, "SMTP_FROM_EMAIL", "sender@example.com")


@pytest.mark.parametrize(
    ("sender", "subject", "body_text"),
    [
        (
            auth.send_verification_email,
            "Your NeuroDev verification code",
            "verification code",
        ),
        (
            auth.send_password_reset_email,
            "Your NeuroDev password reset code",
            "choose a new password",
        ),
    ],
)
def test_email_functions_send_existing_message_through_gmail_api(
    gmail_settings, sender, subject, body_text
):
    token_response = httpx.Response(
        200,
        json={"access_token": "access-token"},
        request=httpx.Request("POST", auth.GMAIL_TOKEN_URL),
    )
    send_response = httpx.Response(
        200,
        json={"id": "message-id"},
        request=httpx.Request("POST", auth.GMAIL_SEND_URL),
    )

    with patch(
        "app.auth.httpx.post",
        side_effect=[token_response, send_response],
    ) as post:
        sender("recipient@example.com", "Sam", "123456")

    token_call, send_call = post.call_args_list
    assert token_call.args == (auth.GMAIL_TOKEN_URL,)
    assert token_call.kwargs["data"]["grant_type"] == "refresh_token"
    assert "scope" not in token_call.kwargs["data"]
    assert token_call.kwargs["timeout"] == auth.GMAIL_SEND_TIMEOUT
    assert send_call.args == (auth.GMAIL_SEND_URL,)
    assert send_call.kwargs["headers"] == {
        "Authorization": "Bearer access-token"
    }

    raw_message = send_call.kwargs["json"]["raw"]
    decoded_message = base64.urlsafe_b64decode(raw_message).decode("utf-8")
    assert "From: sender@example.com" in decoded_message
    assert "To: recipient@example.com" in decoded_message
    assert f"Subject: {subject}" in decoded_message
    assert "123456" in decoded_message
    assert body_text in decoded_message


def test_gmail_api_failure_is_logged_and_raised(gmail_settings, caplog):
    token_response = httpx.Response(
        200,
        json={"access_token": "access-token"},
        request=httpx.Request("POST", auth.GMAIL_TOKEN_URL),
    )
    send_response = httpx.Response(
        403,
        json={"error": "forbidden"},
        request=httpx.Request("POST", auth.GMAIL_SEND_URL),
    )

    with (
        patch("app.auth.httpx.post", side_effect=[token_response, send_response]),
        pytest.raises(
            auth.EmailDeliveryError,
            match="Gmail API email delivery failed",
        ),
    ):
        auth.send_verification_email("recipient@example.com", "Sam", "123456")

    assert "Gmail API send failed with HTTP 403" in caplog.text
    assert "access-token" not in caplog.text


def test_oauth_refresh_failure_is_logged_and_raised(gmail_settings, caplog):
    token_response = httpx.Response(
        401,
        json={"error": "invalid_grant"},
        request=httpx.Request("POST", auth.GMAIL_TOKEN_URL),
    )

    with (
        patch("app.auth.httpx.post", return_value=token_response),
        pytest.raises(
            auth.EmailDeliveryError,
            match="Gmail OAuth token refresh failed",
        ),
    ):
        auth.send_password_reset_email("recipient@example.com", "Sam", "123456")

    assert "Gmail OAuth token refresh failed with HTTP 401" in caplog.text
    assert "refresh-token" not in caplog.text
