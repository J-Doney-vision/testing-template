# AI Template Production

A Python module template for a production-ready computer vision AI using ONNX models and OpenCV for input processing. This template provides a structured setup for loading ONNX models, handling configurations, running inference (single or batch), and post-processing outputs for binary classification tasks (e.g., detection with logits, probabilities, and binary decisions).

## Features
- ONNX Runtime for model inference (CPU/GPU support).
- OpenCV for image input and preprocessing.
- YAML-based configuration for easy customization.
- Detector class for simplified prediction API (binary, probability, logit, or all).
- Warmup, batch limiting, and error handling for production readiness.
- Installable as a Python package via `setup.py` and `setup.cfg`.

## Installation

```bash
pip install -r requirements.txt
pip install .
```

For editable/development mode (recommended during customization):
```bash
pip install -e .
```

## Usage

### Using the Engine Directly
The `Engine` class handles low-level inference and post-processing.

```python
from production.detector.engine import Engine
import cv2

engine = Engine()  # Uses default config
img = cv2.imread('path/to/image.jpg')
result = engine.infer(img)  # Returns list of dicts: [{'logit': float, 'probability': float, 'detected': bool}]
print(result)
```

### Batch Inference
```python
from production.detector.engine import Engine
import cv2

engine = Engine()
images = [cv2.imread(f'path/to/image_{i}.jpg') for i in range(5)]
results = engine.infer(images)  # List of dicts for each image
print(results)
```

### Using the Detector Class (Recommended for Predictions)
The `Detector` class provides a high-level API for predictions.

```python
from production.detector.detector import Detector  # Adjust path if renamed from base_detector.py
import cv2

detector = Detector()  # Uses defaults from config
img = cv2.imread('path/to/image.jpg')

# Binary detection (True/False)
detected = detector.predict(img)
print(f"Detected: {detected}")

# Raw logit
logit = detector.predict(img, output_type='logit')
print(f"Raw logit: {logit}")

# Probability (sigmoid output)
prob = detector.predict(img, output_type='probability')
print(f"Probability: {prob}")

# All outputs
all_results = detector.predict(img, output_type='all')  # (detected, probability, logit)
print(f"All results: {all_results}")
```

### Custom Config
Override defaults via constructor or file:
```python
detector = Detector(device='gpu', threshold=0.6, onnx_path='custom_weights/model.onnx')
```

Or use a custom YAML:
```python
engine = Engine(config_file='path/to/custom_config.yaml')
```

## Testing

Run `pytest test_production.py` or `python test_production.py`.

## Structure

- `production/`: Core package.
  - `__init__.py`: Package initializer.
  - `main.py`: Entry point script for CLI usage (e.g., `ai-production --images path/to/img.jpg`).
  - `vers.py`: Version information.
  - `detector/`: Inference logic.
    - `__init__.py`
    - `engine.py`: Core ONNX inference engine.
  - `weights/`: Model files (e.g., `weight.onnx`).
  - `configs/`: Configuration.
    - `__init__.py`
    - `config.py`: Configuration loader class.
    - `config.yaml`: Default YAML config.
  - `utilities/`: Helpers.
    - `__init__.py`
    - `preprocess.py`: Image preprocessing (replaces tools_for_main_code.py if refactored).
- `tools/`: Testing utilities (e.g., `tools_for_testing_module.py`).
- `test_data/`: Sample images and labels for testing.
- `test_production.py`: Unit tests.
- `setup.py` & `setup.cfg`: Packaging setup.
- `requirements.txt`: Dependencies.
- `.gitignore`, `CHANGELOG.md`, `MANIFEST.in`: Standard project files.

## How to Use This Template on GitHub

This repository is designed as a GitHub template. Here's how to get started:

1. **Create a New Repository from This Template**:
   - Go to the GitHub page for this repository.
   - Click the green "Use this template" button.
   - Enter your new repository name, description, and choose public/private.
   - Click "Create repository from template". This will fork the structure without the commit history.

2. **Clone Your New Repository**:
   ```bash
   git clone https://github.com/your-username/your-new-repo.git
   cd your-new-repo
   ```

3. **Customize the Template**:
   - **Edit Key Files** (What to Edit):
     - `production/configs/config.yaml`: Update `model_path`, `input_size`, `device`, `threshold`, etc., to match your model. Add new params if needed (e.g., class labels for multi-class).
     - `production/weights/weight.onnx`: Replace with your actual ONNX model file (export from PyTorch/TensorFlow).
     - `production/detector/engine.py`: Customize `_postprocess` for your model's output (e.g., handle multi-class, bounding boxes). Adjust assumptions like single logit output. Update `predict` if your task isn't binary classification (e.g., return class labels or detections).
     - `production/utilities/preprocess.py`: Modify preprocessing (e.g., normalization, color channels) to fit your model.
     - `setup.cfg`: Update `name`, `author`, `author_email`, `url`, `description`, `keywords`, `classifiers`, and `python_requires`. Hardcode `install_requires` if you prefer (remove dynamic loading from `setup.py`).
     - `requirements.txt`: Add/remove dependencies (e.g., add `torch` if needed for export).
     - `production/vers.py`: Bump `__version__` as you develop.
     - `CHANGELOG.md`: Log your changes.
     - `test_data/`: Replace with your sample images/labels.
     - `test_production.py`: Add tests for your custom logic.
     - `production/main.py`: Customize CLI args or processing for your use case.
     - `.gitignore`: Add any project-specific ignores (e.g., large datasets).
   - **Rename Files/Packages if Needed**: E.g., rename `detector.py` or the package to fit your domain (e.g., `glasses_detector.py`).
   - **Remove Placeholders**: Delete unused files like sample images if not needed.

4. **Test and Develop**:
   - Install in editable mode: `pip install -e .`
   - Run tests: `pytest test_production.py`
   - Run the main script: `ai-production --images test_data/img_1.jpg --mode all`
   - Commit changes: `git add . && git commit -m "Initial customization"`

5. **Deploy/Publish**:
   - Push to GitHub: `git push origin main`
   - For PyPI: Update `setup.cfg`, then `python setup.py sdist bdist_wheel` and upload via Twine.
   - CI/CD: Add GitHub Actions workflows for testing/linting if desired.