
from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError
MAX_PDF_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_ATTACHMENTS_PER_TYPE = 3
MAX_PDF_TEXT_CHARS = 100_000
MAX_PDF_PAGES = 100
import psycopg
from psycopg_pool import ConnectionPool
from fastapi import (
    FastAPI,
    HTTPException,
    UploadFile,
    File,
    Form,
    Header,
    Depends,
)
from pydantic import BaseModel
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command

from app.config import settings
from app.auth import (
    AuthService,
    AuthenticationError,
    UnverifiedAccountError,
    EmailConfigurationError,
    send_verification_email,
    send_password_reset_email,
)
import os
from app.image_generation import (
    ImageGenerationUnavailable,
    generated_image_path,
)
from app.image_understanding import (
    ImageUnderstandingUnavailable,
    MAX_UPLOAD_BYTES,
    analyze_uploaded_image,
)
from app.memory import memory_service
from app.models import (
    ChatRequest,
    ChatResponse,
    DecisionRequest,
    DecisionResponse,
    HealthResponse,
    MemoryRequest,
    MemoryResponse,
    ProjectCreateRequest,
    ProjectResponse,
)

from app.workflow import build_workflow
logger = logging.getLogger(__name__)


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

def initialize_database() -> None:
    """
    Initialize PostgreSQL using the canonical database schema.
    Existing tables and data are preserved.
    """

    schema_path = (
        Path(__file__).resolve().parent.parent
        / "database"
        / "schema.sql"
    )

    if not schema_path.is_file():
        raise FileNotFoundError(
            f"Database schema file not found: {schema_path}"
        )

    schema_sql = schema_path.read_text(encoding="utf-8")

    with psycopg.connect(settings.POSTGRES_URL) as conn:
        with conn.cursor() as cursor:
            cursor.execute(schema_sql, prepare=False)

        conn.commit()


# ============================================================
# APPLICATION LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Manage PostgreSQL and LangGraph checkpoint lifecycle.
    """

    pool = ConnectionPool(
        conninfo=settings.POSTGRES_URL,
        min_size=1,
        max_size=5,
        kwargs={"autocommit": True},
        open=False,
    )

    try:
        initialize_database()

        pool.open(wait=True)

        checkpointer = PostgresSaver(pool)
        checkpointer.setup()

        app.state.neurodev_workflow = build_workflow(
            checkpointer=checkpointer
        )

        yield

    finally:
        pool.close()


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="NeuroDev - AI-powered second brain for developers.",
    lifespan=lifespan,
)

# ============================================================
# AUTHENTICATION
# ============================================================

auth_service = AuthService()


class SignupRequest(BaseModel):
    name: str
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


class VerifyRequest(BaseModel):
    email: str
    code: str


class EmailRequest(BaseModel):
    email: str


class PasswordResetRequest(BaseModel):
    email: str
    code: str
    new_password: str


def get_current_account(
    x_neurodev_tab: str | None = Header(default=None, alias="X-NeuroDev-Tab"),
):
    account = auth_service.get_session_account(x_neurodev_tab)

    if account is None:
        raise HTTPException(status_code=401, detail="Please sign in again.")

    return account

def require_project_owner(project_id, account):
    try:
        with psycopg.connect(settings.POSTGRES_URL) as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT owner_account_id
                    FROM projects
                    WHERE id = %s
                    """,
                    (project_id,),
                )
                row = cursor.fetchone()

        if row is None:
            raise HTTPException(
                status_code=404,
                detail="Project not found.",
            )

        if row[0] != account["id"]:
            raise HTTPException(
                status_code=403,
                detail="You do not have access to this project.",
            )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Project ownership verification failed.",
        ) from exc

def register_project_session(session_id, project_id, account):
    try:
        with psycopg.connect(settings.POSTGRES_URL) as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT project_id, owner_account_id
                    FROM project_sessions
                    WHERE session_id = %s
                    """,
                    (session_id,),
                )
                row = cursor.fetchone()

                if row is not None:
                    if (
                        str(row[0]) != str(project_id)
                        or row[1] != account["id"]
                    ):
                        raise HTTPException(
                            status_code=403,
                            detail="You do not have access to this session.",
                        )
                    return

                cursor.execute(
                    """
                    SELECT EXISTS (
                        SELECT 1
                        FROM checkpoints
                        WHERE thread_id = %s
                    )
                    """,
                    (session_id,),
                )

                if cursor.fetchone()[0]:
                    raise HTTPException(
                        status_code=403,
                        detail="This existing session cannot be claimed.",
                    )

                cursor.execute(
                    """
                    INSERT INTO project_sessions (
                        session_id,
                        project_id,
                        owner_account_id
                    )
                    VALUES (%s, %s, %s)
                    """,
                    (session_id, project_id, account["id"]),
                )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Session ownership verification failed.",
        ) from exc

@app.post("/auth/signup")
def signup(payload: SignupRequest):
    try:
        account, code = auth_service.create_account(
            name=payload.name.strip(),
            email=payload.email.strip().casefold(),
            password=payload.password,
        )

        send_verification_email(
            account["email"],
            account["name"],
            code,
        )

        return {
            "message": "Account created. Check your email for the verification code.",
            "account": account,
        }

    except AuthenticationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except EmailConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Signup verification email failed")
        raise HTTPException(
            status_code=502,
            detail="Could not send the verification email.",
        ) from exc


@app.post("/auth/verify")
def verify_email(payload: VerifyRequest):
    try:
        account = auth_service.verify_email(
            payload.email.strip().casefold(),
            payload.code.strip(),
        )
        return {
            "message": "Email verified successfully. You can now sign in.",
            "account": account,
        }
    except AuthenticationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/auth/login")
def login(payload: LoginRequest):
    try:
        account = auth_service.authenticate(
            payload.email.strip().casefold(),
            payload.password,
        )
        token, expires_at = auth_service.create_session(account["id"])

        return {
            "account": account,
            "tab_session": token,
            "expires_at": expires_at.isoformat(),
        }

    except UnverifiedAccountError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except AuthenticationError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


@app.get("/auth/me")
def current_user(account=Depends(get_current_account)):
    return {"account": account}


@app.post("/auth/logout")
def logout(
    x_neurodev_tab: str | None = Header(default=None, alias="X-NeuroDev-Tab"),
):
    auth_service.delete_session(x_neurodev_tab)
    return {"message": "Signed out successfully."}


@app.post("/auth/resend-verification")
def resend_verification(payload: EmailRequest):
    email = payload.email.strip().casefold()

    try:
        code = auth_service.issue_verification(email)

        if code:
            account = auth_service.get_unverified_account(email)
            if account:
                send_verification_email(
                    account["email"],
                    account["name"],
                    code,
                )

        return {
            "message": "If the account requires verification, a new code has been sent."
        }

    except EmailConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail="Could not send the verification email.",
        ) from exc


@app.post("/auth/password-reset/request")
def request_password_reset(payload: EmailRequest):
    email = payload.email.strip().casefold()

    try:
        result = auth_service.issue_password_reset(email)

        if result:
            account, code = result
            send_password_reset_email(
                account["email"],
                account["name"],
                code,
            )

        return {
            "message": "If a verified account exists, a password reset code has been sent."
        }

    except EmailConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail="Could not send the password reset email.",
        ) from exc


@app.post("/auth/password-reset/complete")
def complete_password_reset(payload: PasswordResetRequest):
    try:
        auth_service.reset_password(
            payload.email.strip().casefold(),
            payload.code.strip(),
            payload.new_password,
        )
        return {"message": "Password updated successfully. You can now sign in."}

    except AuthenticationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@app.get("/admin/status")
def admin_status(account=Depends(get_current_account)):
    admin_email = settings.NEURODEV_ADMIN_EMAIL.strip().casefold()

    return {
        "is_admin": bool(
            admin_email
            and account["email"].casefold() == admin_email
        )
    }
@app.get("/admin/accounts")
def admin_accounts(account=Depends(get_current_account)):
    admin_email = settings.NEURODEV_ADMIN_EMAIL.strip().casefold()

    if not admin_email:
        raise HTTPException(
            status_code=503,
            detail="Admin access has not been configured.",
        )

    if account["email"].casefold() != admin_email:
        raise HTTPException(status_code=403, detail="Admin access required.")

    return {"accounts": auth_service.list_accounts()}



# ============================================================
# HEALTH
# ============================================================

@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    dependencies = {}

    try:
        memory_service.redis.ping()
        dependencies["redis"] = "connected"
    except Exception:
        dependencies["redis"] = "disconnected"

    try:
        with psycopg.connect(settings.POSTGRES_URL) as conn:
            with conn.cursor() as cursor:
                cursor.execute("SELECT 1")

        dependencies["postgresql"] = "connected"

    except Exception:
        dependencies["postgresql"] = "disconnected"

    return HealthResponse(
        status="ok",
        service=settings.APP_NAME,
        version=settings.APP_VERSION,
        dependencies=dependencies,
    )


# ============================================================
# CHAT
# ============================================================

@app.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    account=Depends(get_current_account),
) -> ChatResponse:
    """
    Start a NeuroDev conversation.

    session_id is used as the LangGraph thread ID.
    """
    require_project_owner(request.project_id, account)
    register_project_session(
        request.session_id,
        request.project_id,
        account,
    )
    try:
        memory_service.save_session_message(
            session_id=request.session_id,
            role="user",
            content=request.question,
        )

        initial_state = {
            "question": request.question,
            "session_id": request.session_id,
            "project_id": request.project_id,
            "images": [],
            "image_descriptions": [],
            "image_context": "",
            "document_context": "",
        }
        config = {
            "configurable": {
                "thread_id": request.session_id,
            }
        }

        result = app.state.neurodev_workflow.invoke(
            initial_state,
            config=config,
        )

        response = result.get("final_response")

        if not response and result.get("requires_user_decision", False):
            response = (
                "A decision conflict was detected. "
                "Please review the previous and new decisions "
                "and submit your choice using the decision endpoint."
            )

        elif not response:
            response = "I could not generate a response."

        memory_service.save_session_message(
            session_id=request.session_id,
            role="assistant",
            content=response,
        )

        return ChatResponse(
            response=response,
            session_id=request.session_id,
            project_id=request.project_id,
            conflict_detected=result.get(
                "conflict_detected",
                False,
            ),
            requires_user_decision=result.get(
                "requires_user_decision",
                False,
            ),
            confidence_score=result.get(
                "confidence_score"
            ),
            previous_decision=result.get(
                "previous_decision"
            ),
            new_decision=result.get(
                "new_decision"
            ),
        )

    except ImageGenerationUnavailable as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Chat processing failed: {str(exc)}",
        ) from exc

# ============================================================
# IMAGE CHAT
# ============================================================


@app.post("/chat/image", response_model=ChatResponse)
async def chat_with_image(
    question: str = Form(...),
    session_id: str = Form(...),
    project_id: str = Form(...),
    image: UploadFile | None = File(default=None),
    images: list[UploadFile] = File(default=[]),
    pdfs: list[UploadFile] = File(default=[]),
    account=Depends(get_current_account),
) -> ChatResponse:
    """
    Analyze up to three images and extract text from up to three PDFs.
    """

    uploads = ([image] if image is not None else []) + images
    all_uploads = uploads + pdfs
    require_project_owner(project_id, account)
    register_project_session(
    session_id,
    project_id,
    account,
)
    try:
        if len(uploads) > MAX_ATTACHMENTS_PER_TYPE:
            raise HTTPException(
                status_code=400,
                detail="A maximum of 3 images is allowed.",
            )

        if len(pdfs) > MAX_ATTACHMENTS_PER_TYPE:
            raise HTTPException(
                status_code=400,
                detail="A maximum of 3 PDFs is allowed.",
            )

        if not all_uploads:
            raise HTTPException(
                status_code=400,
                detail="Attach at least one image or PDF.",
            )

        image_descriptions = []
        image_metadata = []

        for uploaded_image in uploads:
            image_bytes = await uploaded_image.read(
                MAX_UPLOAD_BYTES + 1
            )

            if len(image_bytes) > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="Each image must not exceed 5 MB.",
                )

            description = analyze_uploaded_image(
                image_bytes=image_bytes,
                mime_type=uploaded_image.content_type or "",
                question=question,
            )

            image_descriptions.append(description)

            image_metadata.append({
                "filename": uploaded_image.filename or "uploaded-image",
                "content_type": uploaded_image.content_type or "",
            })

        document_sections = []
        total_document_chars = 0

        for uploaded_pdf in pdfs:
            pdf_bytes = await uploaded_pdf.read(
                MAX_PDF_UPLOAD_BYTES + 1
            )

            if len(pdf_bytes) > MAX_PDF_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="Each PDF must not exceed 10 MB.",
                )

            if uploaded_pdf.content_type not in (
                "application/pdf",
                "application/x-pdf",
            ):
                raise HTTPException(
                    status_code=400,
                    detail="Only PDF documents are supported.",
                )

            try:
                reader = PdfReader(
                    BytesIO(pdf_bytes),
                    strict=False,
                )

                if reader.is_encrypted:
                    raise ValueError(
                        "Password-protected PDFs are not supported."
                    )

                if len(reader.pages) > MAX_PDF_PAGES:
                    raise ValueError(
                        "PDF documents must not exceed 100 pages."
                    )

                extracted_text = []

                for page in reader.pages:
                    page_text = page.extract_text() or ""

                    remaining = (
                        MAX_PDF_TEXT_CHARS - total_document_chars
                    )

                    if remaining <= 0:
                        break

                    extracted_text.append(page_text[:remaining])
                    total_document_chars += min(
                        len(page_text),
                        remaining,
                    )

                document_text = "\n".join(extracted_text).strip()

                if not document_text:
                    raise ValueError(
                        "No readable text found in the PDF. "
                        "Scanned PDFs are not supported yet."
                    )

                document_sections.append(
                    f"Document: {uploaded_pdf.filename or 'uploaded.pdf'}\n"
                    f"{document_text}"
                )

            except (PdfReadError, OSError) as exc:
                raise ValueError(
                    "Uploaded PDF is invalid or unreadable."
                ) from exc

        image_context = "\n\n".join(image_descriptions)
        document_context = "\n\n".join(document_sections)

        memory_service.save_session_message(
            session_id=session_id,
            role="user",
            content=question,
        )

        initial_state = {
            "question": question,
            "session_id": session_id,
            "project_id": project_id,
            "images": image_metadata,
            "image_descriptions": image_descriptions,
            "image_context": image_context,
            "document_context": document_context,
        }

        config = {
            "configurable": {
                "thread_id": session_id,
            }
        }

        result = app.state.neurodev_workflow.invoke(
            initial_state,
            config=config,
        )

        response = result.get("final_response")

        if not response and result.get("requires_user_decision", False):
            response = (
                "A decision conflict was detected. "
                "Please review the previous and new decisions "
                "and submit your choice using the decision endpoint."
            )

        elif not response:
            response = "I could not generate a response."

        memory_service.save_session_message(
            session_id=session_id,
            role="assistant",
            content=response,
        )

        return ChatResponse(
            response=response,
            session_id=session_id,
            project_id=project_id,
            conflict_detected=result.get(
                "conflict_detected",
                False,
            ),
            requires_user_decision=result.get(
                "requires_user_decision",
                False,
            ),
            confidence_score=result.get("confidence_score"),
            previous_decision=result.get("previous_decision"),
            new_decision=result.get("new_decision"),
        )

    except HTTPException:
        raise

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except ImageUnderstandingUnavailable as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Attachment chat processing failed: {str(exc)}",
        ) from exc

    finally:
        for uploaded_file in all_uploads:
            await uploaded_file.close()


# ============================================================
# DECISION RESOLUTION
# ============================================================

@app.post("/decision", response_model=DecisionResponse)
def resolve_decision(
    request: DecisionRequest,
    account=Depends(get_current_account),
) -> DecisionResponse:
    """
    Resume a paused LangGraph workflow after
    the developer resolves a decision conflict.
    """

    config = {
        "configurable": {
            "thread_id": request.session_id,
        }
    }
    require_project_owner(request.project_id, account)

    register_project_session(
        request.session_id,
        request.project_id,
        account,
    )
    try:
        result = app.state.neurodev_workflow.invoke(
            Command(
                resume={
                    "decision": request.decision,
                    "reason": request.reason,
                }
            ),
            config=config,
        )

        final_decision = result.get(
            "final_decision",
            request.decision,
        )

        final_response = result.get(
            "final_response",
            f"Decision resolved: {final_decision}",
        )

        memory_service.save_session_message(
            session_id=request.session_id,
            role="assistant",
            content=final_response,
        )

        return DecisionResponse(
            success=True,
            message=final_response,
            final_decision=final_decision,
            reason=request.reason,
            memory_saved=result.get(
                "memory_saved",
                False,
            ),
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Decision resolution failed: {str(exc)}",
        ) from exc


# ============================================================
# MEMORY
# ============================================================

@app.post("/memory", response_model=MemoryResponse)
def save_memory(
    request: MemoryRequest,
    account=Depends(get_current_account),
) -> MemoryResponse:
    """
    Manually save a piece of long-term project memory.
    """
    require_project_owner(request.project_id, account)
    register_project_session(
    request.session_id,
    request.project_id,
    account,
    )
    try:
        metadata = {
            **request.metadata,
            "session_id": request.session_id,
            "source": "developer",
        }

        memory_id = memory_service.save_memory(
            project_id=request.project_id,
            content=request.content,
            memory_type=request.memory_type,
            metadata=metadata,
        )

        if request.memory_type == "decision":
            memory_service.save_decision(
                project_id=request.project_id,
                decision=request.content,
                reason=metadata.get("reason", ""),
                source="developer",
                confidence=float(
                    metadata.get("confidence", 1.0)
                ),
                metadata=metadata,
                )

        return MemoryResponse(
            success=True,
            message="Memory saved successfully.",
            memory_id=memory_id,
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Memory save failed: {str(exc)}",
        ) from exc


# ============================================================
# PROJECT
# ============================================================

@app.post("/projects", response_model=ProjectResponse)
def create_project(
    request: ProjectCreateRequest,
    account=Depends(get_current_account),
) -> ProjectResponse:
    """Create a new project in PostgreSQL."""

    project_id = uuid.uuid4()

    try:
        with psycopg.connect(settings.POSTGRES_URL) as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO projects (
                        id,
                        name,
                        description,
                        owner_account_id
                    )
                    VALUES (%s, %s, %s, %s)
                    """,
                    (
                        project_id,
                        request.name,
                        request.description,
                        account["id"],
                    ),
                )

            conn.commit()

        return ProjectResponse(
            project_id=str(project_id),
            name=request.name,
            description=request.description,
            owner_account_id=account["id"],
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Project creation failed: {str(exc)}",
        ) from exc


# ============================================================
# GENERATED IMAGES
# ============================================================

@app.get("/generated-images/{image_id}.webp")
def serve_generated_image(image_id: str):
    """
    Serve generated images stored locally.

    Only valid generated image IDs are accepted.
    """

    path = generated_image_path(image_id)

    if path is None or not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Generated image not found.",
        )

    return FileResponse(
        path,
        media_type="image/webp",
    )


# ============================================================
# ROOT
# ============================================================

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend" / "public"


@app.get("/")
def root():
    index_file = FRONTEND_DIR / "index.html"

    if not index_file.is_file():
        raise HTTPException(
            status_code=500,
            detail="NeuroDev frontend index.html not found.",
        )

    return FileResponse(index_file, media_type="text/html")


app.mount(
    "/",
    StaticFiles(directory=FRONTEND_DIR),
    name="frontend",
)
