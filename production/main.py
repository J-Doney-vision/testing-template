"""
This module provides a Detector class for detecting objects or classifications in images using ONNX models.
It leverages the Engine for model loading, preprocessing, and inference.
The class is designed to be flexible, allowing users to specify device, model path, and threshold, with defaults loaded from config.

Key Principles Applied (from refactoring.guru):
- Extract Class: Separated detection logic into a dedicated class.
- Parameterize Method: Made constructor and methods configurable with parameters.
- Replace Conditional with Polymorphism: Not directly applicable, but used flags for output types.
- Inline Temp/Extract Variable: Used meaningful variable names for clarity.
- Documentation: Added docstrings to class and methods for self-documentation.

Usage Example:
    detector = Detector()
    # Assume img is a numpy array loaded via cv2.imread(image_path)
    result = detector.predict(img)  # Returns True/False
    logits = detector.predict(img, output_type='logit')  # Returns float logit
"""

import numpy as np
from typing import Union, Tuple
import cv2
from production.detector.engine import Engine
from production.configs.config import Configuration

class Detector:
    def __init__(
        self,
        device: str = None,
        onnx_path: str = None,
        threshold: float = None
    ):
        """
        Initialize the Detector class.

        Args:
            device (str, optional): Execution device, either 'cpu' or 'gpu'. If None, uses default from config.
            onnx_path (str, optional): Custom path to the ONNX file. If None, uses default from config.
            threshold (float, optional): Probability threshold for binary detection (positive if >= threshold). If None, uses default from config.
        """
        config = Configuration()
        self.threshold = threshold if threshold is not None else config.general_config['threshold']
        if onnx_path is not None:
            config.model_config['model_path'] = onnx_path
        if device is not None:
            config.model_config['device'] = device
        self.engine = Engine(config=config)

    def predict(
        self,
        image: np.ndarray,
        output_type: str = 'binary'
    ) -> Union[bool, float, Tuple[bool, float, float]]:
        """
        Predict on the given image.

        Args:
            image (np.ndarray): Numpy image array (will be preprocessed internally).
            output_type (str): Type of output: 'binary' for True/False, 'probability' for prob, 'logit' for raw logit, 'all' for tuple (binary, prob, logit). Defaults to 'binary'.

        Returns:
            Union[bool, float, Tuple[bool, float, float]]: Depending on output_type.
        """
        result_dict = self.engine.infer(image)[0]  # Get dict for single image
        detected = result_dict['detected']
        probability = result_dict['probability']
        logit = result_dict['logit']

        if output_type == 'binary':
            return detected
        elif output_type == 'probability':
            return probability
        elif output_type == 'logit':
            return logit
        else:  # 'all'
            return detected, probability, logit

if __name__ == "__main__":
    # Example usage (comment out or remove in production)
    detector = Detector()
    sample_image_path = 'test_data/img_1.jpg'  # Replace with actual path
    img = cv2.imread(sample_image_path)

    detected = detector.predict(img)
    print(f"Detected: {detected}")
    logit = detector.predict(img, output_type='logit')
    print(f"Raw logit: {logit}")
    prob = detector.predict(img, output_type='probability')
    print(f"Probability: {prob}")
    all_results = detector.predict(img, output_type='all')
    print(f"All results: {all_results}")