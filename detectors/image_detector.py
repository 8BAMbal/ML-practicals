import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import config
from .common import build_result
from .face_utils import crop_face

_model = None


def _get_model():
    global _model
    if _model is None:
        if not os.path.exists(config.IMAGE_MODEL_PATH):
            raise FileNotFoundError("Image model not found. Train it first: python train_image.py")
        _model = load_model(config.IMAGE_MODEL_PATH)
    return _model


def predict_fake_prob(bgr):
    rgb = cv2.cvtColor(cv2.resize(bgr, config.IMG_SIZE), cv2.COLOR_BGR2RGB).astype("float32")
    p_real = float(_get_model().predict(rgb[np.newaxis], verbose=0)[0][0])
    return 1.0 - p_real


def analyze_image(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError("Could not read the image file.")
    face, found = crop_face(img)
    fake_prob = predict_fake_prob(face)
    return build_result(fake_prob, {"face_detected": "Yes" if found else "No (whole image used)"})