"""
Layanan pemuatan model dan inferensi untuk API FastAPI.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib

from ml.preprocessing import extract_risk_indicators

DEFAULT_MODEL_PATH = Path("models/classifier.joblib")
DEFAULT_METRICS_PATH = Path("models/model_metrics.json")

LABEL_DESCRIPTIONS = {
    "Ham": "Pesan normal / aman (bukan spam maupun phishing).",
    "Phishing": "Berpotensi berbahaya! Terindikasi upaya pencurian data atau tautan mencurigakan.",
    "Spam": "Pesan promosi massal atau iklan yang tidak diinginkan.",
}


class MessageClassifierService:
    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        metrics_path: Path = DEFAULT_METRICS_PATH,
    ) -> None:
        self.model_path = model_path
        self.metrics_path = metrics_path
        self.pipeline = None
        self.label_map = {0: "Ham", 1: "Phishing", 2: "Spam"}
        self.trained_at = None
        self.metrics: Dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        if self.model_path.exists():
            artifact = joblib.load(self.model_path)
            self.pipeline = artifact["pipeline"]
            self.label_map = artifact.get("label_map", self.label_map)
            self.trained_at = artifact.get("trained_at")
        if self.metrics_path.exists():
            self.metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))

    @property
    def is_model_loaded(self) -> bool:
        return self.pipeline is not None

    def predict(self, text: str) -> Dict[str, Any]:
        if not self.is_model_loaded:
            raise RuntimeError(
                "Model belum dilatih. Jalankan 'python -m ml.train --data-path data/df.csv' terlebih dahulu."
            )

        probs = self.pipeline.predict_proba([text])[0]
        classes = self.pipeline.classes_

        probabilities: Dict[str, float] = {}
        for cls_idx, prob in zip(classes, probs):
            label_name = self.label_map.get(int(cls_idx), str(cls_idx))
            probabilities[label_name] = round(float(prob), 4)

        best_label = max(probabilities, key=probabilities.get)
        confidence = probabilities[best_label]
        risk_info = extract_risk_indicators(text)

        return {
            "label": best_label,
            "confidence": confidence,
            "description": LABEL_DESCRIPTIONS.get(best_label, ""),
            "probabilities": probabilities,
            "risk_analysis": risk_info,
        }

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        return [self.predict(t) for t in texts]

    def get_info(self) -> Dict[str, Any]:
        return {
            "model_loaded": self.is_model_loaded,
            "model_path": str(self.model_path),
            "trained_at": self.trained_at,
            "classes": list(self.label_map.values()),
            "metrics": self.metrics,
        }
