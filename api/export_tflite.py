"""
Export trained weights to TFLite for serving.

    python -m api.export_tflite --weights result/trained_model.h5 --out weights/capsnet.tflite
"""
import argparse
import os

import tensorflow as tf

from capsulenet import CapsNet

parser = argparse.ArgumentParser()
parser.add_argument("--weights", default="result/trained_model.h5")
parser.add_argument("--out", default="weights/capsnet.tflite")
args = parser.parse_args()

train_model, eval_model, _ = CapsNet(input_shape=(28, 28, 1), n_class=10, routings=3)
train_model.load_weights(args.weights)  # eval_model shares these layers
tflite = tf.lite.TFLiteConverter.from_keras_model(eval_model).convert()
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "wb") as f:
    f.write(tflite)
print("Wrote %s (%.1f MB)" % (args.out, len(tflite) / 1e6))
