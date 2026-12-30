"""Smoke test: send 200 MNIST test digits through the API and report accuracy."""
import io, os
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from api.app import app
from capsulenet import load_mnist

client = TestClient(app)
assert client.get("/health").json()["status"] == "ok"
_, (x, y) = load_mnist()
correct = 0
for i in range(200):
    buf = io.BytesIO(); Image.fromarray((x[i, :, :, 0] * 255).astype(np.uint8)).save(buf, "PNG")
    r = client.post("/predict", files={"file": ("d.png", buf.getvalue(), "image/png")})
    correct += r.json()["digit"] == int(y[i].argmax())
print("API accuracy on 200 test digits:", correct / 200)
# black-on-white digit (like a drawing) should be auto-inverted
buf = io.BytesIO(); Image.fromarray(255 - (x[0, :, :, 0] * 255).astype(np.uint8)).resize((280, 280)).save(buf, "PNG")
print("inverted large image ->", client.post("/predict?reconstruction=true", files={"file": ("d.png", buf.getvalue())}).json()["digit"], "expected", int(y[0].argmax()))
print("bad file ->", client.post("/predict", files={"file": ("x.txt", b"hello")}).status_code)
