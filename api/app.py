"""
FastAPI service for a trained CapsNet MNIST model.

Run:
    uvicorn api.app:app --host 0.0.0.0 --port 8000
Env:
    CAPSNET_WEIGHTS  path to weights file (default: result/trained_model.h5)
"""
import base64
import io
import os
import sys

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from capsulenet import CapsNet  # noqa: E402

WEIGHTS = os.environ.get("CAPSNET_WEIGHTS", "result/trained_model.h5")
MAX_BYTES = 5 * 1024 * 1024

# Weights were saved from the training model; eval_model shares the same layers.
_train_model, eval_model, _ = CapsNet(input_shape=(28, 28, 1), n_class=10, routings=3)
_train_model.load_weights(WEIGHTS)

app = FastAPI(title="CapsNet MNIST API", version="1.0")


def preprocess(raw: bytes) -> np.ndarray:
    """Turn any image into a 28x28 white-digit-on-black array in [0,1], like MNIST."""
    try:
        img = Image.open(io.BytesIO(raw)).convert("L")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="File is not a readable image")
    # MNIST digits are light on dark. If the background (border) is light, invert.
    arr = np.asarray(img, dtype=np.float32)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    if border.mean() > 127:
        img = ImageOps.invert(img)
    img = img.resize((28, 28), Image.LANCZOS)
    return (np.asarray(img, dtype=np.float32) / 255.0).reshape(1, 28, 28, 1)


@app.get("/health")
def health():
    return {"status": "ok", "weights": WEIGHTS}


@app.post("/predict")
async def predict(file: UploadFile = File(...),
                  reconstruction: bool = Query(False, description="Return decoder reconstruction as base64 PNG")):
    raw = await file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image larger than 5 MB")
    x = preprocess(raw)
    lengths, recon = eval_model.predict(x, verbose=0)
    lengths = lengths[0]
    # Capsule lengths are independent "presence" scores in [0,1], not a softmax.
    result = {
        "digit": int(lengths.argmax()),
        "confidence": float(lengths.max()),
        "capsule_lengths": {str(i): round(float(v), 4) for i, v in enumerate(lengths)},
    }
    if reconstruction:
        buf = io.BytesIO()
        Image.fromarray((recon[0, :, :, 0] * 255).astype(np.uint8)).save(buf, format="PNG")
        result["reconstruction_png_base64"] = base64.b64encode(buf.getvalue()).decode()
    return result
