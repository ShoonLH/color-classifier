import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from inference import load_model, predict_color, MODEL_PATH

st.set_page_config(page_title="Color Classifier", page_icon="🎨")
st.title("Real-time Color Identification")
st.write("Capture a sample color or upload a photo from your device. Images are used for this prediction and are not saved by the app.")


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)


try:
    model = get_model()
except (OSError, ImportError, ValueError) as error:
    st.error(f"Model setup required: {error}")
    st.info("See README.md for the local model path and runtime dependencies.")
    st.stop()

source = st.radio("Image source", ["Upload image", "Camera"], horizontal=True)
if source == "Camera":
    image_file = st.camera_input("အရောင်စစ်ဆေးရန် ဓာတ်ပုံရိုက်ပါ (Capture a color)")
else:
    image_file = st.file_uploader("Choose a sample image", type=["png", "jpg", "jpeg", "webp"])

if image_file is None:
    st.info("Choose an image or switch to Camera to try the classifier.")
else:
    try:
        with Image.open(image_file) as sample:
            label, confidence = predict_color(model, sample)
            preview = ImageOps.exif_transpose(sample).convert("RGB")
        image_column, result_column = st.columns([3, 2])
        with image_column:
            st.image(preview, caption="Input image", width="stretch")
        with result_column:
            st.metric("Predicted color", label.title())
            st.metric("Model confidence", f"{confidence:.2f}%")
    except (OSError, UnidentifiedImageError, ValueError) as error:
        st.error(f"Could not classify this image: {error}")
