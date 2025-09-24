import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from production.detector.engine import Engine
from production.detector.base_detector import BaseDetector
from production.configs.config import Configuration
from production.utilities.tools_for_main_code import preprocess_image  # Adjust if refactored to preprocess.py
from tools.image_utils import mock_image
import yaml
from pathlib import Path
import onnxruntime as ort

# Fixtures
@pytest.fixture
def default_config():
    """Fixture for default config data."""
    return {
        "general_config": {
            "threshold": 0.5,
            "batch_size_limit": 32,
            "enable_postprocess": True,
            "warmup_images": 0  # Set to 0 to avoid warmup in tests
        },
        "model_config": {
            "model_path": "weights/weight.onnx",
            "input_size": [224, 224],
            "device": "cpu"
        }
    }

@pytest.fixture
def temp_config_file(tmp_path, default_config):
    """Create a temporary config YAML file."""
    config_path = tmp_path / "config.yaml"
    with open(config_path, "w") as f:
        yaml.safe_dump(default_config, f)
    return str(config_path)

@pytest.fixture
def mock_session():
    """Mock ONNX InferenceSession."""
    session = MagicMock(spec=ort.InferenceSession)
    session.get_inputs.return_value = [MagicMock(name="input")]
    session.get_outputs.return_value = [MagicMock(name="output")]
    session.run.return_value = [np.array([[0.5]])]  # Mock logit output
    return session

@pytest.fixture
def mock_ort():
    """Patch onnxruntime for testing."""
    with patch("onnxruntime.InferenceSession") as mock_inf:
        yield mock_inf

# Tests for Configuration
def test_configuration_load_default(temp_config_file):
    with patch("production.configs.config.Configuration.default_config_path", Path(temp_config_file)):
        config = Configuration()
    assert config.general_config["threshold"] == 0.5
    assert config.model_config["device"] == "cpu"

def test_configuration_load_custom(temp_config_file):
    config = Configuration(config_file=temp_config_file)
    assert config.model_config["input_size"] == [224, 224]

def test_configuration_override_kwargs(temp_config_file):
    with patch("production.configs.config.Configuration.default_config_path", Path(temp_config_file)):
        config = Configuration(threshold=0.7, model_config={"device": "gpu"})
    assert config.general_config["threshold"] == 0.7
    assert config.model_config["device"] == "gpu"

def test_configuration_nested_override(temp_config_file):
    with patch("production.configs.config.Configuration.default_config_path", Path(temp_config_file)):
        config = Configuration(**{"model_config.device": "gpu"})
    assert config.model_config["device"] == "gpu"

def test_configuration_missing_file():
    with pytest.raises(FileNotFoundError):
        Configuration(config_file="nonexistent.yaml")

def test_configuration_missing_sections(temp_config_file):
    invalid_config = {"general_config": {}}
    with open(temp_config_file, "w") as f:
        yaml.safe_dump(invalid_config, f)
    with pytest.raises(ValueError, match="model_config"):
        Configuration(config_file=temp_config_file)

def test_configuration_validate_invalid_device(temp_config_file, default_config):
    default_config["model_config"]["device"] = "invalid"
    with open(temp_config_file, "w") as f:
        yaml.safe_dump(default_config, f)
    with pytest.raises(ValueError, match="Invalid device"):
        Configuration(config_file=temp_config_file)

def test_configuration_validate_invalid_model_path(temp_config_file, default_config):
    default_config["model_config"]["model_path"] = "nonexistent.onnx"
    with open(temp_config_file, "w") as f:
        yaml.safe_dump(default_config, f)
    with pytest.raises(FileNotFoundError, match="Model file not found"):
        Configuration(config_file=temp_config_file)

def test_configuration_validate_invalid_input_size(temp_config_file, default_config):
    default_config["model_config"]["input_size"] = [0, 0]
    with open(temp_config_file, "w") as f:
        yaml.safe_dump(default_config, f)
    with pytest.raises(ValueError, match="Invalid input_size"):
        Configuration(config_file=temp_config_file)

def test_configuration_validate_invalid_threshold(temp_config_file, default_config):
    default_config["general_config"]["threshold"] = 1.5
    with open(temp_config_file, "w") as f:
        yaml.safe_dump(default_config, f)
    with pytest.raises(ValueError, match="Invalid threshold"):
        Configuration(config_file=temp_config_file)

# Tests for Engine
def test_engine_init_default(temp_config_file, mock_ort, mock_session):
    mock_ort.return_value = mock_session
    with patch("production.configs.config.Configuration.default_config_path", Path(temp_config_file)):
        engine = Engine()
    assert engine.device == "cpu"
    assert engine.threshold == 0.5
    mock_ort.assert_called_with("weights/weight.onnx", providers=["CPUExecutionProvider"])

def test_engine_init_gpu(temp_config_file, default_config, mock_ort, mock_session):
    default_config["model_config"]["device"] = "gpu"
    with open(temp_config_file, "w") as f:
        yaml.safe_dump(default_config, f)
    with patch("onnxruntime.get_available_providers", return_value=["CUDAExecutionProvider"]):
        mock_ort.return_value = mock_session
        engine = Engine(config_file=temp_config_file)
    mock_ort.assert_called_with("weights/weight.onnx", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])

def test_engine_infer_single(temp_config_file, mock_ort, mock_session):
    mock_ort.return_value = mock_session
    with patch("production.configs.config.Configuration.default_config_path", Path(temp_config_file)):
        engine = Engine()
    img = mock_image()
    result = engine.infer(img)
    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0]["logit"] == 0.5
    assert result[0]["probability"] == pytest.approx(0.6224593312018546)  # sigmoid(0.5)
    assert result[0]["detected"] is True  # Since 0.622 > 0.5

def test_engine_infer_batch(temp_config_file, mock_ort, mock_session):
    mock_session.run.return_value = [np.array([[0.5], [ -1.0]])]  # Batch outputs
    mock_ort.return_value = mock_session
    with patch("production.configs.config.Configuration.default_config_path", Path(temp_config_file)):
        engine = Engine()
    images = [mock_image(), mock_image()]
    results = engine.infer(images)
    assert len(results) == 2
    assert results[0]["detected"] is True
    assert results[1]["detected"] is False

def test_engine_infer_no_postprocess(temp_config_file, default_config, mock_ort, mock_session):
    default_config["general_config"]["enable_postprocess"] = False
    with open(temp_config_file, "w") as f:
        yaml.safe_dump(default_config, f)
    mock_ort.return_value = mock_session
    engine = Engine(config_file=temp_config_file)
    img = mock_image()
    result = engine.infer(img)
    assert isinstance(result[0], np.ndarray)

def test_engine_batch_limit_exceeded(temp_config_file, mock_ort):
    mock_ort.return_value = MagicMock()
    with patch("production.configs.config.Configuration.default_config_path", Path(temp_config_file)):
        engine = Engine()
    images = [mock_image() for _ in range(33)]  # Exceed default 32
    with pytest.raises(ValueError, match="Batch size exceeds limit"):
        engine.infer(images)

# Tests for BaseDetector
def test_base_detector_init_default(temp_config_file, mock_ort, mock_session):
    mock_ort.return_value = mock_session
    with patch("production.configs.config.Configuration.default_config_path", Path(temp_config_file)):
        detector = BaseDetector()
    assert detector.threshold == 0.5
    assert detector.engine.device == "cpu"

def test_base_detector_predict_binary(temp_config_file, mock_ort, mock_session):
    mock_ort.return_value = mock_session
    with patch("production.configs.config.Configuration.default_config_path", Path(temp_config_file)):
        detector = BaseDetector()
    img = mock_image()
    result = detector.predict(img)
    assert result is True  # Based on mock logit 0.5 -> prob > 0.5

def test_base_detector_predict_logit(temp_config_file, mock_ort, mock_session):
    mock_ort.return_value = mock_session
    with patch("production.configs.config.Configuration.default_config_path", Path(temp_config_file)):
        detector = BaseDetector()
    img = mock_image()
    result = detector.predict(img, output_type='logit')
    assert result == 0.5

def test_base_detector_predict_probability(temp_config_file, mock_ort, mock_session):
    mock_ort.return_value = mock_session
    with patch("production.configs.config.Configuration.default_config_path", Path(temp_config_file)):
        detector = BaseDetector()
    img = mock_image()
    result = detector.predict(img, output_type='probability')
    assert result == pytest.approx(0.6224593312018546)

def test_base_detector_predict_all(temp_config_file, mock_ort, mock_session):
    mock_ort.return_value = mock_session
    with patch("production.configs.config.Configuration.default_config_path", Path(temp_config_file)):
        detector = BaseDetector()
    img = mock_image()
    detected, prob, logit = detector.predict(img, output_type='all')
    assert detected is True
    assert prob == pytest.approx(0.6224593312018546)
    assert logit == 0.5

def test_base_detector_invalid_output_type(temp_config_file, mock_ort, mock_session):
    mock_ort.return_value = mock_session
    with patch("production.configs.config.Configuration.default_config_path", Path(temp_config_file)):
        detector = BaseDetector()
    img = mock_image()
    with pytest.raises(ValueError, match="Invalid output_type"):
        detector.predict(img, output_type='invalid')

# Tests for Utilities
def test_preprocess_image():
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    preprocessed = preprocess_image(img, [50, 50])
    assert preprocessed.shape == (1, 3, 50, 50)  # Batch, CHW
    assert preprocessed.dtype == np.float32
    assert np.all(preprocessed >= 0) and np.all(preprocessed <= 1)