from fastapi import FastAPI
from datetime import datetime, timezone

app = FastAPI(
    title="ARSLAN PLUS Intelligence API",
    version="0.1.0",
    description="Isolated research API. No live trading or trained model is enabled.",
)

@app.get("/")
def root():
    return {
        "system": "ARSLAN PLUS",
        "status": "research_scaffold",
        "model_ready": False,
        "trading_enabled": False,
    }

@app.get("/health")
def health():
    return {"ok": True, "utc": datetime.now(timezone.utc).isoformat()}

@app.get("/v1/intelligence/status")
def intelligence_status():
    return {
        "feature_engine": "scaffold",
        "predictive_model": "untrained",
        "decision": "WAIT",
        "reason": "No validated, trained model is loaded.",
        "live_execution": False,
    }
