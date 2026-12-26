# Color Classifier

A Streamlit interface for the coursework MobileNetV2 color classifier. Capture a color using your camera or upload a sample image to see one of twelve color labels and model confidence.

## Setup

Use Python 3.12 with a TensorFlow-supported platform. The included dependency versions were verified with the original local model.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Copy the authorized local `color_model.h5` from your coursework into `models/`. Then start the demo.

```sh
streamlit run app.py --server.address 127.0.0.1
```

The model path is resolved relative to the project. The original model, training images, and camera captures are excluded from this publishing copy. Without the model, the application displays setup guidance. Camera access is optional if a sample image is uploaded.

## Project structure

- app.py — camera and upload interface.
- inference.py — 150 × 150 RGB MobileNetV2 preprocessing and prediction.
- notebooks/train_color_model.ipynb — portable original training approach.
- models/ and data/ — instructions for local artifacts.
- tests/ — prediction contract checks.

```sh
python -m unittest discover -s tests -v
```

The preprocessing, prediction mapping and missing-file tests passed. With the original authorized local HDF5 file, TensorFlow 2.20.0 and Python 3.12, real model inference on a synthetic RGB image also passed. The Streamlit 1.50.0 app was tested both without the model and with it, including the ready-to-capture guidance. To repeat the real model check, set COLOR_TEST_MODEL_PATH to your authorized local HDF5 file and run the same tests. Physical webcam testing and redistribution permissions for the training images and model remain pending. No accuracy guarantee is claimed.
