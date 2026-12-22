"""Test-session setup, run before any test module is imported.

`app.core.config.settings` is a module-level singleton read once at first
import, so a per-test `monkeypatch.setenv(...)` only takes effect if that
import hasn't happened yet — and pytest imports every test module's
top-level statements during collection, before any fixture runs. In
practice several test modules import app.* at module scope, so whatever
this file does first is what the whole session gets.

Three things need forcing here:
1. Tests get their own database, separate from the dev server's ./vie.db —
   sharing a path meant pytest would either collide with a running
   `uvicorn app.main:app` holding the file open, or silently test against
   whatever schema the dev server happened to leave behind.
2. The database and the uploads live in a temporary folder made for this
   session. So every session starts from an empty schema, nothing is left in
   ./uploads, and several sessions can run at the same time.
3. A real .env with live API credentials (video-LLM backend, LangSmith
   tracing) must not leak into the test session — real .env is for running
   the app, not for pytest making live network calls on every run. Setting
   these in os.environ (not .env) takes precedence over .env in
   pydantic-settings, so this reliably overrides it regardless of what's
   configured for actual runs.
"""

import atexit
import os
import shutil
import tempfile
from pathlib import Path

_session = Path(tempfile.mkdtemp(prefix="vie_test_"))
atexit.register(shutil.rmtree, _session, ignore_errors=True)

os.environ["DATABASE_URL"] = f"sqlite:///{(_session / 'vie_test.db').as_posix()}"
os.environ["UPLOAD_DIR"] = str(_session / "uploads")
os.environ["VIDEO_LLM_BACKEND"] = "none"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
