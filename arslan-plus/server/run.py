"""Simple launcher for ARSLAN PLUS on Pydroid 3.
Run this file from the arslan-plus/server folder.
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
    print("Automatic background training is disabled.")
    uvicorn.run(
        "app.main:app",
        host="127.0.0.1",
        port=8765,
        log_level="info",
        workers=1,
        access_log=True,
    )
