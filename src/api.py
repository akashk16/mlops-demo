from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import io
import logging
import torch
from PIL import Image

from src.infer import ModelService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Brain Tumor Classifier")

try:
    model_service = ModelService()
    logger.info("ModelService initialized successfully.")
except Exception as e:
    logger.exception(f"Failed to initialize ModelService: {e}")
    # Let the app start but requests will fail with 500
    model_service = None


@app.get("/health")
def health():
    status = "ok" if model_service is not None else "error"
    return {"status": status, "model": "braintumorcnn"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model_service is None:
        raise HTTPException(
            status_code=500,
            detail="Model not initialized. Check server logs for details.",
        )

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        logger.exception(f"Failed to read image: {e}")
        raise HTTPException(status_code=400, detail="Invalid image file")

    try:
        pred_class, probs = model_service.predict_image(image)
    except Exception as e:
        logger.exception(f"Inference failed: {e}")
        raise HTTPException(status_code=500, detail="Inference failed")

    return {
        "prediction": pred_class,
        "confidence": float(probs.max()),
        "probabilities": {
            model_service.class_names[i]: float(probs[i])
            for i in range(len(probs))
        },
    }

