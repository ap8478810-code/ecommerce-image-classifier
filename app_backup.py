
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Page configuration
st.set_page_config(
    page_title="AI Product Classifier",
    page_icon="🛍️",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "models/best_product_mobilenetv2_finetuned.keras",
        custom_objects={"preprocess_input": preprocess_input}
    )
    return model

model = load_model()

# Class names
class_names = ["Apparel", "Electronics", "Home"]

# Application heading
st.title("🛍️ AI-Powered E-Commerce Product Classifier")

st.write(
    "Upload a product image and our trained MobileNetV2 model "
    "will classify it into one of three categories."
)

st.divider()

# Image uploader
st.subheader("Upload Your Product Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded Product", width=300)

    # Prepare image for model
    resized_image = image.resize((224, 224))
    img_array = np.array(resized_image, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)

    # Make prediction
    predictions = model.predict(img_array, verbose=0)[0]

    predicted_index = np.argmax(predictions)
    predicted_class = class_names[predicted_index]
    confidence = predictions[predicted_index] * 100

    with col2:
        st.subheader("Prediction Result")
        st.success(f"Category: {predicted_class}")
        st.metric("Confidence", f"{confidence:.2f}%")

        st.subheader("Class Probabilities")

        for i, class_name in enumerate(class_names):
            probability = float(predictions[i]) * 100
            st.write(f"**{class_name}: {probability:.2f}%**")
            st.progress(float(predictions[i]))
