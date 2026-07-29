# SRISHTI SHIKSHA — RAG & Context Engine

## About The Project
This project is the RAG (Retrieval-Augmented Generation) & Context Engine workstream for the SRISHTI SHIKSHA Conversational Voice Tutor. It encompasses the RAG Engine, RAG Router, Context Engine, vector stores, reranker, and context REST routes.

## Documentation
- Built using **Python 3.11+**.
- Uses **FastAPI** for providing context and REST routes.
- Designed with **offline-first** architecture: models, vectors (via Chroma), and embeddings are persisted locally to prevent network dependency.
- Employs **pytest** for comprehensive test coverage.
- Configured via `pyproject.toml`.

## How to Run

1. **Environment Setup:**
   Ensure you have Python 3.11 installed. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

2. **Install Dependencies:**
   Install the core required packages:
   ```bash
   pip install -e .
   ```

3. **Install Developer Dependencies:**
   If you plan to run tests and linters:
   ```bash
   pip install -e ".[dev]"
   ```

4. **Running Tests:**
   The project uses `pytest`. Run tests using:
   ```bash
   pytest
   ```

5. **Starting the Application:**
   Run the FastAPI server using Uvicorn:
   ```bash
   uvicorn ai_engine.main:app --reload
   ```
