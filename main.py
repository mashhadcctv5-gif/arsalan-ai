"""Compatibility entrypoint for Railway's repository-root FastAPI dev launcher."""
from pathlib import Path
import sys

SERVER_DIR = Path(__file__).resolve().parent / "arslan-plus" / "server"
sys.path.insert(0, str(SERVER_DIR))

from app.main import app  # noqa: E402,F401
