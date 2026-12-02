"""ASGI entry point: ``uvicorn audit_copilot.api.main:app``. Configured by environment:
AUDIT_DB, AUDIT_STATE_DIR, AUDIT_LLM (fake|azure), AUDIT_POLICY_DIR, AUDIT_EMBEDDINGS."""

from audit_copilot.api.app import create_app

app = create_app()
