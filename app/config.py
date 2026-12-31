
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # --------------------------------------------------
    # Application
    # --------------------------------------------------
    APP_NAME: str = "NeuroDev"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True

    # --------------------------------------------------
    # Groq LLM
    # --------------------------------------------------
    GROQ_API_KEY: str
    GROQ_MODEL: str = "openai/gpt-oss-120b"
    GROQ_TEMPERATURE: float = 0.2

    # --------------------------------------------------
    # Cloudflare Workers AI - Embeddings
    # --------------------------------------------------
    CLOUDFLARE_ACCOUNT_ID: str
    CLOUDFLARE_API_TOKEN: str
    EMBEDDING_MODEL: str

    # --------------------------------------------------
    # Redis - Short Term Memory
    # --------------------------------------------------
    REDIS_URL: str = "redis://localhost:6379/0"
    REDIS_TTL: int = 86400

    # --------------------------------------------------
    # PostgreSQL - Structured Memory
    # --------------------------------------------------
    POSTGRES_URL: str

    # --------------------------------------------------
    # pgvector
    # --------------------------------------------------
    VECTOR_COLLECTION: str = "neurodev_memory"
    VECTOR_DIMENSION: int = 1024

    # --------------------------------------------------
    # Application Settings
    # --------------------------------------------------
    MAX_RETRIEVAL_RESULTS: int = 5
    CONFIDENCE_THRESHOLD: float = 0.70

    # --------------------------------------------------
    # Authentication
    # --------------------------------------------------
    AUTH_VERIFICATION_MINUTES: int = 15
    AUTH_VERIFICATION_MAX_ATTEMPTS: int = 5
    AUTH_SESSION_DAYS: int = 30

    # --------------------------------------------------
    # Email - Gmail API
    # --------------------------------------------------
    GMAIL_CLIENT_ID: str = ""
    GMAIL_CLIENT_SECRET: str = ""
    GMAIL_REFRESH_TOKEN: str = ""

    # Legacy SMTP settings retained for existing deployments; delivery uses Gmail API.
    SMTP_HOST: str = ""
    SMTP_PORT: int = 587
    SMTP_USERNAME: str = ""
    SMTP_PASSWORD: str = ""
    SMTP_FROM_EMAIL: str = ""
    SMTP_USE_SSL: bool = False
    SMTP_STARTTLS: bool = True
    NEURODEV_ADMIN_EMAIL: str = ""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


settings = Settings()
