from pathlib import Path
from typing import Optional
import yaml


class Configuration:
    def __init__(self, config_file: Optional[str] = None, **kwargs):
        """
        Initializes the Configuration class.

        Args:
            config_file (str, optional): The path to the YAML configuration file. Defaults to None.
            **kwargs: Additional keyword arguments to override configuration settings.

        Returns:
            None
        """
        self.default_config_path = Path(__file__).parent / "config.yaml"

        config_path = config_file or self.default_config_path
        self._load_from_yaml(config_path)

        # Override with kwargs (now supports nested overrides if key is like 'model_config.device')
        for key, value in kwargs.items():
            if '.' in key:
                section, subkey = key.split('.', 1)
                if hasattr(self, section):
                    getattr(self, section)[subkey] = value
            elif hasattr(self, key):
                setattr(self, key, value)

        self.validate()

    def _load_from_yaml(self, config_file: str):
        """
        Loads configuration settings from a YAML file.

        Args:
            config_file (str): The path to the YAML configuration file.

        Raises:
            FileNotFoundError: If the configuration file does not exist.
            ValueError: If the YAML file is missing required sections ('general_config', 'model_config').

        Returns:
            None
        """
        config_path = Path(config_file)
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_file}")
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        if "general_config" not in config:
            raise ValueError("YAML file must contain 'general_config' section")
        if "model_config" not in config:
            raise ValueError("YAML file must contain 'model_config' section")

        self.general_config = config["general_config"]
        self.model_config = config["model_config"]

    def validate(self):
        """
        Validates the configuration settings for production.

        Checks the device, model path, input size, threshold, etc.

        Raises:
            ValueError: If any configuration is invalid.
            FileNotFoundError: If model_path does not exist.

        Returns:
            None
        """
        # Validate model_path
        model_path = Path(self.model_config.get('model_path', ''))
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # Validate device
        device = self.model_config.get('device', '').lower()
        if device not in ['cpu', 'gpu']:
            raise ValueError(f"Invalid device: {device}. Must be 'cpu' or 'gpu'.")

        # Validate input_size
        input_size = self.model_config.get('input_size')
        if not (isinstance(input_size, list) and len(input_size) == 2 and all(isinstance(x, int) and x > 0 for x in input_size)):
            raise ValueError(f"Invalid input_size: {input_size}. Must be a list of two positive integers.")

        # Validate threshold
        threshold = self.general_config.get('threshold')
        if not (isinstance(threshold, (int, float)) and 0 <= threshold <= 1):
            raise ValueError(f"Invalid threshold: {threshold}. Must be between 0 and 1.")

        # Validate batch_size_limit
        batch_size_limit = self.general_config.get('batch_size_limit')
        if not (isinstance(batch_size_limit, int) and batch_size_limit > 0):
            raise ValueError(f"Invalid batch_size_limit: {batch_size_limit}. Must be a positive integer.")

        # Validate warmup_images
        warmup_images = self.general_config.get('warmup_images')
        if not (isinstance(warmup_images, int) and warmup_images >= 0):
            raise ValueError(f"Invalid warmup_images: {warmup_images}. Must be a non-negative integer.")

        # Validate enable_postprocess (bool)
        enable_postprocess = self.general_config.get('enable_postprocess')
        if not isinstance(enable_postprocess, bool):
            raise ValueError(f"Invalid enable_postprocess: {enable_postprocess}. Must be a boolean.")