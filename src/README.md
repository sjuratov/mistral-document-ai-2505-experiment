This folder contains a prototype multi-user frontend (Streamlit) and backend (FastAPI)
that wrap the existing `process_document.py` script without modifying it.

Per-component environments and secrets
-------------------------------------
To make the frontend and backend independently manageable, the project uses separate dependency lists
and separate `.env` placeholders for each component. This lets you create/manage Python environments
per component (for example one venv for the backend and another for the frontend). The FastAPI backend
will import and call into the existing `process_document.py` module; its `.env` file is the recommended
place to store secrets like `AZURE_API_KEY` so the imported module can find them via `load_dotenv()`.

Environment setup with uv
-------------------------
Each component uses `uv` for dependency management and environment isolation. First, generate
`pyproject.toml` files from the existing `requirements.txt` files:

```cmd
cd src\backend
uv init --no-workspace
uv add -r requirements.txt

cd ..\frontend
uv init --no-workspace
uv add -r requirements.txt
```

This creates `pyproject.toml` and lock files for reproducible environments.

Local run (development)
-----------------------
The instructions below assume Windows `cmd.exe`. Each component gets its own environment managed by
`uv sync` and uses `uv run` to execute commands in the isolated environment.

1) Backend (FastAPI)

```cmd
cd src\backend
uv sync
# populate secrets in src\backend\.env, e.g. AZURE_API_KEY=your_key_here
uv run uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

2) Frontend (Streamlit)

```cmd
cd src\frontend
uv sync
# optionally set BACKEND_URL in src\frontend\.env (default: http://localhost:8000)
uv run streamlit run app.py
```

Open http://localhost:8501 to use the Streamlit frontend. By default the frontend talks to the backend
at http://localhost:8000; adjust `src\frontend\.env` or the Streamlit `secrets` if you need a different URL.

Notes
-----
- `uv sync` creates separate virtual environments for each component based on their `pyproject.toml`
- `uv run <command>` executes commands within the component's isolated environment
- Uploaded files and per-session outputs are stored under `src_storage/<session_id>` in the repo while
  running locally. For production / Azure deployment you'll want to replace this with durable storage
  (Azure Blob) and secure the endpoints.
- No authentication is included in this prototype; add auth before production deployment.
- The backend imports `process_document.py` unchanged; put any required keys (for example `AZURE_API_KEY`)
  into `src\backend\.env` so `load_dotenv()` can pick them up when the backend is started from that
  working directory.

