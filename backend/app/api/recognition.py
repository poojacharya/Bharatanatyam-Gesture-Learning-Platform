import logging

from fastapi import APIRouter, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from backend.app.schemas.recognition import (
    MudraPredictionResponse,
    NavarasaPredictionResponse,
)
from backend.app.services.mudra_inference import (
    InvalidImageError,
    get_mudra_inference_service,
)
from backend.app.services.navarasa_inference import get_navarasa_inference_service


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/recognition", tags=["recognition"])
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@router.post("/mudra", response_model=MudraPredictionResponse)
async def recognize_mudra(
    file: UploadFile = File(..., description="A single-hand image (JPEG or PNG)."),
) -> MudraPredictionResponse:
    """Classify exactly one detected hand; multiple hands are not guessed between."""
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=415,
            detail="Upload must use an image content type.",
        )

    image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image upload exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB limit.",
        )
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    try:
        service = get_mudra_inference_service()
        return await run_in_threadpool(service.predict_image, image_bytes)
    except InvalidImageError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except (FileNotFoundError, ImportError, OSError, RuntimeError) as error:
        logger.exception("Mudra inference is unavailable.")
        raise HTTPException(
            status_code=503,
            detail=f"Mudra inference is unavailable: {error}",
        ) from error


@router.post("/navarasa", response_model=NavarasaPredictionResponse)
async def recognize_navarasa(
    file: UploadFile = File(..., description="A single-face image (JPEG or PNG)."),
) -> NavarasaPredictionResponse:
    """Classify exactly one face; multiple faces are not guessed between."""
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=415,
            detail="Upload must use an image content type.",
        )

    image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image upload exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB limit.",
        )
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    try:
        service = get_navarasa_inference_service()
        return await run_in_threadpool(service.predict_image, image_bytes)
    except InvalidImageError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except (FileNotFoundError, ImportError, OSError, RuntimeError, ValueError) as error:
        logger.exception("Navarasa inference is unavailable.")
        raise HTTPException(
            status_code=503,
            detail=f"Navarasa inference is unavailable: {error}",
        ) from error
