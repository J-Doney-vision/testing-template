import pytest
from production.detector.base_detector import BaseDetector
from production.configs.config import load_config
from tools.tools_for_testing_module import mock_image

def test_detector_inference():
    config = load_config('production/configs/config.yaml')
    detector = BaseDetector(config['model_path'])
    img = mock_image()  # From testing tools
    result = detector.infer(img)
    assert result is not None, "Inference failed"

# Add more tests as needed