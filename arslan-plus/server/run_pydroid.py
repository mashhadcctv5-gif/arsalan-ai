"""Pydroid 3 launcher for the isolated ARSLAN PLUS local API.

Run this file from the extracted arslan-plus/server directory.
Data and model artifacts are stored beside this file in ./arslan_data.
"""
from pathlib import Path
import os
import sys

SERVER_DIR = Path(__file__).resolve().parent
os.environ.setdefault("ARSLAN_DATA_DIR", str(SERVER_DIR / "arslan_data"))
os.environ.setdefault("ARSLAN_AUTO_LEARNING", "0")

if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import uvicorn

if __name__ == "__main__":
    print("Starting ARSLAN PLUS local API at http://127.0.0.1:8765")
    print("Automatic background training is disabled to protect phone resources.")
    print("Use the API's manual training endpoint when you intentionally want to train.")
    uvicorn.run(
        "app.main:app",
        host="127.0.0.1",
        port=8765,
        log_level="info",
        workers=1,
        access_log=True,
    )
