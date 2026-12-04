"""
Sentiment Analysis API - Amazon Video Games Reviews
Jalankan:  uvicorn app.main:app --reload --port 8000
Swagger :  http://127.0.0.1:8000/docs
"""
import hashlib
import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import joblib
from fastapi import Depends, FastAPI, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger("sentiment-api")
logging.basicConfig(level=logging.INFO)

# ----------------------------- Konfigurasi ---------------------------------
MODEL_NAME = "sentiment-logreg"
MODEL_PATH = Path(os.getenv("MODEL_PATH", "model/sentiment_model.joblib"))
DEFAULT_API_KEY = "dev-secret-key-change-me"
API_KEY = os.getenv("API_KEY", DEFAULT_API_KEY)
THRESHOLD = 0.5
MAX_TEXT_LENGTH = 10_000

if API_KEY == DEFAULT_API_KEY:
    logger.warning("API_KEY memakai nilai default. Set env var API_KEY untuk produksi!")


# ----------------------------- Model loading -------------------------------
def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Model di-load SEKALI saat server start, bukan per request."""
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model tidak ditemukan di {MODEL_PATH.resolve()}")
    app.state.model = joblib.load(MODEL_PATH)
    app.state.model_version = _file_hash(MODEL_PATH)
    app.state.pos_idx = list(app.state.model.classes_).index(1)  # 1 = positive
    logger.info("Model dimuat: %s (version %s)", MODEL_PATH, app.state.model_version)
    yield


app = FastAPI(
    title="Amazon Video Games Sentiment API",
    description=(
        "Backend service untuk klasifikasi sentimen ulasan (TF-IDF + Logistic Regression).\n\n"
        "**Autentikasi:** kirim header `x-api-key`. Di Swagger klik tombol **Authorize**."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# ----------------------------- Autentikasi ---------------------------------
api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)


async def verify_api_key(key: Optional[str] = Security(api_key_header)) -> None:
    # compare_digest -> perbandingan constant-time, tahan timing attack
    if key is None or not secrets.compare_digest(key.encode(), API_KEY.encode()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )


# ----------------------------- Schema --------------------------------------
class PredictRequest(BaseModel):
    text: str = Field(
        ...,
        description="Isi ulasan (WAJIB).",
        examples=["Great graphics and super fun gameplay!"],
    )
    title: Optional[str] = Field(
        None,
        description="Judul ulasan (opsional). Jika ada, digabung: '<title> <text>' (sama seperti saat training).",
        examples=["Best game ever"],
    )

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("text must not be empty")
        if len(v) > MAX_TEXT_LENGTH:
            raise ValueError(f"text too long (max {MAX_TEXT_LENGTH} characters)")
        return v


class PredictResponse(BaseModel):  # Response case_B
    model_name: str
    model_version: str
    label: Literal["positive", "negative"]
    score: float
    threshold: float
    status: str


# ----------------------------- Endpoint ------------------------------------
@app.get("/health", tags=["Utility"])
def health():
    return {
        "status": "ok",
        "model_name": MODEL_NAME,
        "model_version": app.state.model_version,
    }


@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=["Prediction"],
    dependencies=[Depends(verify_api_key)],
    summary="Prediksi sentimen ulasan",
)
def predict(payload: PredictRequest):
    """
    `score` = probabilitas kelas **positive** (P(y=1)).
    `label` = `positive` jika `score >= threshold`, selain itu `negative`.
    """
    title = (payload.title or "").strip()
    # Sama persis dengan saat training: title + " " + text
    full_text = f"{title} {payload.text}" if title else payload.text

    try:
        score = float(app.state.model.predict_proba([full_text])[0][app.state.pos_idx])
    except Exception:
        logger.exception("Inference error")
        raise HTTPException(status_code=500, detail="Inference failed")

    return PredictResponse(
        model_name=MODEL_NAME,
        model_version=app.state.model_version,
        label="positive" if score >= THRESHOLD else "negative",
        score=score,
        threshold=THRESHOLD,
        status="ok",
    )
