# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

## [0.3.0] - 2025-09-23
### Added
- Updated setup.py and setup.cfg for cleaner packaging and dynamic version loading.
- Fixed invalid specifier in python_requires.
- Refactored main.py to use high-level Detector class for predictions.
- Added BaseDetector class in base_detector.py with predict method for binary, probability, logit, or all outputs.
- Updated Engine to accept config object and return processed dict {'detected': bool, 'probability': float, 'logit': float} in infer.
- Enhanced Configuration class with nested kwarg overrides and comprehensive validation (e.g., device, model_path, threshold checks).
- Updated requirements.txt with newer library versions.
- Added comprehensive unit tests in test_production.py covering Configuration, Engine, BaseDetector, and utilities.
- Updated README.md with detailed usage examples, structure overview, and GitHub template customization guide.

## [0.2.0] - 2025-09-22
### Added
- Error handling with try-except in key operations.
- Logging instead of print statements.
- Expanded config options: batch_size_limit, enable_postprocess, warmup_images.
- Warmup inference in Engine init for performance optimization.
- Updated README with Engine examples.

## [0.1.0] - 2025-09-22
### Added
- Initial template structure for ONNX-based computer vision module.
