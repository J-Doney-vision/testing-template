"""
Updated Engine to accept config object and to perform post-processing that returns a dict with 'detected', 'probability', 'logit'.
Assumes the model outputs a single logit value for binary classification; adjust _postprocess if your model differs (e.g., multi-class).
Refactoring: Extracted output processing to _postprocess; now infer returns list of dicts if postprocess enabled, else raw.
"""
import onnxruntime as ort
import numpy as np
from typing import Union, List, Optional, Dict, Any
import logging
from production.configs.config import Configuration
from production.utilities.preprocess import preprocess_image

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Engine:
    def __init__(self, config: Optional[Configuration] = None, config_file: Optional[str] = None):
        """
        Initializes the Engine with configuration.

        Args:
            config (Optional[Configuration]): Pre-loaded config object. Takes precedence over config_file.
            config_file (Optional[str]): Path to custom config YAML. Defaults to None (uses default).
        """
        try:
            self.config = config or Configuration(config_file)
            self.model_path = self.config.model_config['model_path']
            self.input_size = self.config.model_config['input_size']
            self.device = self.config.model_config['device'].lower()
            self.threshold = self.config.general_config['threshold']
            self.batch_size_limit = self.config.general_config.get('batch_size_limit', 32)
            self.enable_postprocess = self.config.general_config.get('enable_postprocess', True)
            self.warmup_images = self.config.general_config.get('warmup_images', 0)

            providers = self._get_execution_providers()
            self.session = self._load_model(providers)

            # Get input/output names (assuming single input/output for simplicity; adjust if needed)
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name

            self._log_device_info()

            if self.warmup_images > 0:
                self._warmup()
        except Exception as e:
            logger.error(f"Initialization failed: {str(e)}")
            raise

    def _get_execution_providers(self) -> List[str]:
        """Determines the execution providers based on the configured device and availability."""
        available_providers = ort.get_available_providers()

        if self.device == 'gpu':
            if 'CUDAExecutionProvider' in available_providers:
                return ['CUDAExecutionProvider', 'CPUExecutionProvider']
            else:
                return ['CPUExecutionProvider']
        else:
            return ['CPUExecutionProvider']

    def _load_model(self, providers: List[str]) -> ort.InferenceSession:
        """Loads the ONNX model with the given providers."""
        try:
            return ort.InferenceSession(self.model_path, providers=providers)
        except FileNotFoundError:
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        except ort.onnxruntime.OrtInvalidArgument as e:
            raise ValueError(f"Invalid model or configuration: {str(e)}")
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {str(e)}")

    def _log_device_info(self) -> None:
        """Logs whether the engine is running on CPU or GPU."""
        actual_provider = self.session.get_providers()[0]
        if actual_provider == 'CUDAExecutionProvider':
            logger.info("Running on GPU")
        else:
            logger.info("Running on CPU")

    def _warmup(self) -> None:
        """Performs warmup inference with dummy images."""
        try:
            logger.info(f"Performing warmup with {self.warmup_images} dummy images...")
            dummy_images = [np.random.rand(*self.input_size, 3).astype(np.float32) for _ in range(self.warmup_images)]
            _ = self.infer(dummy_images)
            logger.info("Warmup completed.")
        except Exception as e:
            logger.warning(f"Warmup failed: {str(e)}")

    def infer(self, images: Union[np.ndarray, List[np.ndarray]]) -> Union[List[Dict[str, Any]], List[np.ndarray]]:
        """
        Runs inference on a single image or batch of images.

        Args:
            images: Single numpy array (HWC) or list of numpy arrays.

        Returns:
            List of dicts {'detected': bool, 'probability': float, 'logit': float} if postprocess enabled,
            or list of raw np.ndarray outputs otherwise.
        """
        try:
            images = self._normalize_to_list(images)
            if len(images) > self.batch_size_limit:
                raise ValueError(f"Batch size exceeds limit: {len(images)} > {self.batch_size_limit}")

            preprocessed = self._preprocess_images(images)
            batch_input = np.concatenate(preprocessed, axis=0)
            outputs = self._run_inference(batch_input)
            results = self._split_outputs(outputs, len(images))
            if self.enable_postprocess:
                return [self._postprocess(res) for res in results]
            return results
        except ValueError as e:
            logger.error(f"Input validation failed: {str(e)}")
            raise
        except RuntimeError as e:
            logger.error(f"Inference runtime error: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"Inference failed: {str(e)}")
            raise

    def _normalize_to_list(self, images: Union[np.ndarray, List[np.ndarray]]) -> List[np.ndarray]:
        """Ensures the input is a list of images."""
        if isinstance(images, np.ndarray):
            return [images]
        if not all(isinstance(img, np.ndarray) for img in images):
            raise ValueError("All inputs must be numpy arrays")
        return images

    def _preprocess_images(self, images: List[np.ndarray]) -> List[np.ndarray]:
        """Preprocesses each image."""
        try:
            return [preprocess_image(img, self.input_size) for img in images]
        except Exception as e:
            raise ValueError(f"Preprocessing failed: {str(e)}")

    def _run_inference(self, batch_input: np.ndarray) -> List[np.ndarray]:
        """Executes the model inference."""
        try:
            return self.session.run([self.output_name], {self.input_name: batch_input})
        except ort.onnxruntime.OrtInvalidArgument as e:
            raise ValueError(f"Invalid input for model: {str(e)}")
        except Exception as e:
            raise RuntimeError(f"Model execution failed: {str(e)}")

    def _split_outputs(self, outputs: List[np.ndarray], batch_size: int) -> List[np.ndarray]:
        """Splits the batched outputs into individual results."""
        # Assuming single output; adjust based on model
        return [outputs[0][i] for i in range(batch_size)]

    def _postprocess(self, output: np.ndarray) -> Dict[str, Any]:
        """
        Post-processes the raw model output to compute logit, probability, and detected.

        Assumes binary classification with single logit output; adjust for your model.

        Args:
            output: Raw model output for one image.

        Returns:
            Dict with 'logit' (float), 'probability' (float), 'detected' (bool).
        """
        logit = output.squeeze().item()  # Convert to scalar float
        probability = 1 / (1 + np.exp(-logit))  # Sigmoid
        detected = probability >= self.threshold
        return {'logit': logit, 'probability': probability, 'detected': detected}