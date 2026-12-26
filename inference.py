"""Image preparation and inference for the local MobileNetV2 color model."""
from pathlib import Path
import numpy as np
from PIL import ImageOps

CLASS_NAMES = ("black", "blue", "brown", "green", "grey", "orange",
               "pink", "purple", "red", "silver", "white", "yellow")
MODEL_PATH = Path(__file__).resolve().parent / "models" / "color_model.h5"

def prepare_image(image):
    rgb = ImageOps.exif_transpose(image).convert("RGB").resize((150, 150))
    # Equivalent to MobileNetV2 preprocess_input in TensorFlow mode.
    pixels = np.asarray(rgb, dtype=np.float32) / 127.5 - 1.0
    return np.expand_dims(pixels, axis=0)

def predict_color(model, image):
    scores = np.asarray(model.predict(prepare_image(image), verbose=0))
    if scores.shape != (1, len(CLASS_NAMES)) or not np.isfinite(scores).all():
        raise ValueError("The model must return twelve finite class scores.")
    if np.any(scores < 0) or np.any(scores > 1):
        raise ValueError("The model must return normalized confidence scores.")
    index = int(np.argmax(scores[0]))
    return CLASS_NAMES[index], float(scores[0,index] * 100)

def load_model(path=MODEL_PATH):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("Place your authorized color_model.h5 in the models/ directory.")
    from tensorflow.keras.models import load_model as keras_load
    model = keras_load(path, compile=False)
    if tuple(model.input_shape[1:]) != (150,150,3) or model.output_shape[-1] != len(CLASS_NAMES):
        raise ValueError("This model does not match the 150 × 150 RGB, twelve-class contract.")
    return model
