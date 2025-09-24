import cv2
import numpy as np

def preprocess_image(img, size):
    # Resize and normalize for ONNX input
    resized = cv2.resize(img, tuple(size))
    normalized = resized.astype(np.float32) / 255.0
    # Assume RGB, CHW format; adjust for your model
    return np.transpose(normalized, (2, 0, 1))[np.newaxis, ...]  # Batch dim