from contextlib import asynccontextmanager
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.recognition import router as recognition_router
from backend.app.services.mudra_inference import (
    close_mudra_inference_service,
    get_mudra_inference_service,
)
from backend.app.services.navarasa_inference import (
    close_navarasa_inference_service,
    get_navarasa_inference_service,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        get_mudra_inference_service()
        get_navarasa_inference_service()
        yield
    finally:
        close_navarasa_inference_service()
        close_mudra_inference_service()

app = FastAPI(
    title="Bharatanatyam Gesture and Facial Expression Learning Platform",
    description="API for the Bharatanatyam Gesture and Facial Expression Learning Platform.",
    version="0.1.0",
    lifespan=lifespan,
)
cors_origins = [
    origin.strip().rstrip("/")
    for origin in os.environ.get(
        "CORS_ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]
if "*" in cors_origins:
    raise ValueError("CORS_ALLOWED_ORIGINS must list explicit origins, not '*'.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.include_router(recognition_router)


@app.get("/")
def read_root() -> dict[str, str]:
    return {
        "message": "Welcome to the Bharatanatyam Gesture and Facial Expression Learning Platform!"
    }


@app.get("/health")
def read_health() -> dict[str, str]:
    return {"status": "healthy"}
