"""Compatibility entrypoint for Railway's FastAPI development launcher.

Production uses ``uvicorn app.main:app`` from the Dockerfile. Railway's
sandbox dev launcher invokes ``uvicorn main:app`` from this service root.
"""

from app.main import app

__all__ = ["app"]
