"""Entry point for Streamlit Community Cloud, or locally: ``streamlit run streamlit_app.py``.

Runs the UI in demo mode: on first start it generates the synthetic company and runs one
audit, so the app opens with findings waiting for review. It uses the offline demo model
unless Azure OpenAI settings are given as Streamlit secrets (AUDIT_LLM = "azure" plus the
AZURE_OPENAI_* keys from .env.example).
"""

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)  # policies/, evals/ and data/ are relative to the repository root

try:  # optional secrets (Streamlit Cloud: app settings -> Secrets)
    import streamlit as st

    for key, value in st.secrets.items():
        if isinstance(value, str | int | float | bool):
            os.environ.setdefault(key, str(value))
except Exception:  # no secrets configured: stay on the offline demo model
    pass

os.environ.setdefault("AUDIT_DEMO", "1")
runpy.run_path(str(ROOT / "src" / "audit_copilot" / "ui" / "app.py"), run_name="__main__")
