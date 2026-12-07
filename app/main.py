"""Creates the FastAPI app: the error handlers and the endpoints.

Run (from CV_task4):  python run.py [--impl cpp|python] [--reload]   (see run.py)
"""

import logging
import uuid

import project4
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse

from app import implementation
from app.image_codec import decode_image, encode_png_base64
from app.segmentation_routes import router as segmentation_router
from app.thresholding_routes import router as thresholding_router

logger = logging.getLogger(__name__)

app = FastAPI(title="Project 4: thresholding and segmentation")
app.include_router(thresholding_router)  # point a: /api/threshold/...
app.include_router(segmentation_router)  # point b: /api/segment/...


# ---------------------------------------------------------------------------
# Errors (plan 8.3)
# ---------------------------------------------------------------------------
@app.exception_handler(ValueError)
async def bad_input_handler(request: Request, exc: ValueError) -> JSONResponse:
    """Bad input (not an image, or C++ rejected a setting) -> 400 with a short, clear message."""
    return JSONResponse(status_code=400, content={"error": str(exc)})


@app.exception_handler(Exception)
async def internal_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Any other error -> 500 with ONLY an error id. The details go to the server log, never to the client."""
    error_id = uuid.uuid4().hex
    logger.error("Internal error %s on %s %s", error_id, request.method, request.url.path, exc_info=exc)
    return JSONResponse(status_code=500, content={"error": "Internal Server Error", "id": error_id})


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/implementation")
def implementation_in_use() -> dict:
    """Which code runs the methods that exist in both Python and C++ (D32): "cpp" or "python"."""
    return {"implementation": implementation.CV_IMPL}


@app.post("/api/grayscale")
def grayscale(file: UploadFile = File(...)) -> dict:
    """Skeleton endpoint (K5): uploaded image -> gray image (base64 PNG), computed in C++."""
    img = decode_image(file.file.read())
    gray = project4.to_grayscale(img)
    return {"gray": encode_png_base64(gray)}
