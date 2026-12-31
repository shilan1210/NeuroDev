# NeuroDev

### AI Second Brain for Developers

NeuroDev is an AI-powered second brain designed to help developers manage projects, preserve important decisions, and retrieve useful information through conversational AI.

It combines persistent memory, semantic search, project management, and AI assistance in one application.

## Features

- User registration, email verification, login, and logout.
- User profile and session management.
- AI-powered developer chat.
- Project creation and management.
- Persistent storage of developer decisions and memories.
- Semantic memory retrieval using vector embeddings.
- Short-term memory and session caching.
- Uploaded-image understanding.
- AI image generation.
- LangGraph-based conversation and checkpoint persistence.
- Admin status and account-management interface.

## Technology Stack

### Backend
- Python
- FastAPI
- LangGraph
- PostgreSQL
- pgvector
- Redis

### Frontend
- HTML
- CSS
- JavaScript

### AI Services
- Groq — conversational AI.
- Cloudflare Workers AI — BGE-M3 embeddings.
- Cloudflare FLUX — image generation.

## Architecture

NeuroDev uses a layered architecture:

1. **Frontend:** Provides the user interface for authentication, projects, chat, and memory interaction.
2. **FastAPI backend:** Handles API requests, authentication, project operations, and AI workflows.
3. **PostgreSQL:** Primary persistent database for developer memories, decisions, projects, and conversation checkpoints.
4. **pgvector:** Supports semantic similarity search over stored memories.
5. **Redis:** Provides short-term and session-related caching.
6. **AI services:** Provide conversational responses, embeddings, and image generation.

## Memory System

NeuroDev combines multiple memory layers:

- **Short-term memory:** Stores temporary conversational context using Redis.
- **Decision memory:** Preserves important project decisions in PostgreSQL.
- **Semantic memory:** Stores vector embeddings and supports similarity-based retrieval through pgvector.
- **Checkpoint persistence:** Uses PostgreSQL-backed LangGraph checkpoints to preserve workflow state.

The embedding model is Cloudflare Workers AI BGE-M3 with a configured vector dimension of 1024.

## Authentication

NeuroDev provides account-based authentication, including:

- Signup and email verification.
- Login and logout.
- Password-reset workflow.
- Tab-specific session handling.
- Password hashing using PBKDF2-SHA256 with random salts.

Authentication data is stored separately from the main project-memory database.

## API

The backend exposes endpoints for health checks, authentication, chat, projects, decisions, memory, and generated images.

Important endpoints include:

| Endpoint | Purpose |
|---|---|
| `GET /health` | Service health |
| `POST /chat` | AI conversation |
| `POST /projects` | Create a project |
| `POST /decision` | Save a decision |
| `POST /memory` | Save memory |
| `POST /auth/signup` | Register an account |
| `POST /auth/login` | Login |
| `POST /auth/logout` | Logout |

The chat and authenticated session workflows use the `X-NeuroDev-Tab` request header.

## Environment Configuration

Configure the required environment variables before running the application.

Typical configuration includes:

- PostgreSQL connection settings.
- Redis connection settings.
- Groq API credentials.
- Cloudflare account ID and API token.
- SMTP settings for email verification and password reset.
- Admin email configuration.
- Embedding and vector database settings.

**Never commit real API keys, passwords, database credentials, or SMTP credentials to GitHub.**

Use environment variables or a private environment file.

## Deployment

The backend has been deployed using Render.

**Live API:**  
https://neurodev-api.onrender.com

**GitHub Repository:**  
https://github.com/shilan1210/NeuroDev

Health-check endpoint:

https://neurodev-api.onrender.com/health

## Local Development

1. Clone the repository:

   ```bash
   git clone https://github.com/shilan1210/NeuroDev.git
   cd NeuroDev