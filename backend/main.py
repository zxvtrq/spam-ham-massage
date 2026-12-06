"""
Backend FastAPI untuk Sistem Deteksi Chat/Email Spam, Ham, dan Phishing.
Menyediakan REST API (/api/*) sekaligus menyajikan antarmuka web JavaScript (frontend/).
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.predictor import MessageClassifierService

app = FastAPI(
    title="Spam, Ham & Phishing Detector API",
    description="API Machine Learning berbasis Python untuk mengklasifikasikan pesan menjadi Ham, Phishing, atau Spam.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = MessageClassifierService()
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000, description="Isi pesan atau email yang akan dianalisis.")


class BatchPredictRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=100, description="Daftar pesan (maksimal 100 per permintaan).")


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": service.is_model_loaded,
    }


@app.get("/api/model-info")
def model_info():
    return service.get_info()


@app.post("/api/reload-model")
def reload_model():
    service.load()
    return {
        "reloaded": True,
        "model_loaded": service.is_model_loaded,
    }


@app.post("/api/predict")
def predict_message(payload: PredictRequest):
    if not service.is_model_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model ML belum tersedia. Jalankan training terlebih dahulu: python -m ml.train --data-path data/df.csv",
        )
    return service.predict(payload.text)


@app.post("/api/predict-batch")
def predict_batch(payload: BatchPredictRequest):
    if not service.is_model_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model ML belum tersedia. Jalankan training terlebih dahulu: python -m ml.train --data-path data/df.csv",
        )
    cleaned_inputs = [t.strip() for t in payload.texts if t and t.strip()]
    if not cleaned_inputs:
        raise HTTPException(status_code=400, detail="Tidak ada teks valid untuk diprediksi.")
    results = service.predict_batch(cleaned_inputs)
    return {"count": len(results), "results": results}


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def serve_index():
        return FileResponse(str(FRONTEND_DIR / "index.html"))
