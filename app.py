import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# Page setup
st.set_page_config(page_title="Lung X-Ray AI", page_icon="🩺")

# Title
st.title("🩺 Lung Disease Detection")
st.caption("Upload a chest X-ray image")

# Load model
model = tf.keras.models.load_model("lung_model.h5")
classes = ["Lung Opacity", "Normal", "Viral Pneumonia"]

# Upload
file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if file:
    image = Image.open(file)
    st.image(image, use_column_width=True)

    # Preprocess
    img = image.resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    # Predict
    pred = model.predict(img)
    idx = np.argmax(pred)
    conf = np.max(pred) * 100

    st.subheader("Prediction")

    # Result
    if classes[idx] == "Normal":
        st.success(f"✅ Normal ({conf:.2f}%)")
    else:
        st.error(f"⚠️ {classes[idx]} ({conf:.2f}%)")

    # Confidence
    st.subheader("Confidence")
    for i, p in enumerate(pred[0]):
        st.progress(float(p))
        st.write(f"{classes[i]}: {p*100:.2f}%")