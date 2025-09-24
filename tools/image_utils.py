import numpy as np

def mock_image(shape=(224, 224, 3)):
    # Generate a random image for testing
    return np.random.randint(0, 255, shape, dtype=np.uint8)