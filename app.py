
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import hashlib
import cv2
import io
import os

from PIL import Image
from datetime import datetime
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Product AI Studio",
    page_icon="🛍️",
    layout="wide"
)


# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
}

[data-testid="stSidebar"] {
    background-color: #ffffff;
    border-right: 1px solid #e5e7eb;
}

h1, h2, h3 {
    color: #172033;
}

p, label, span {
    color: #344054;
}

div[data-testid="stMetric"] {
    background-color: #ffffff;
    border: 1px solid #e5e7eb;
    padding: 18px;
    border-radius: 12px;
}

.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 8px 20px;
}

.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    return tf.keras.models.load_model(
        "models/best_product_mobilenetv2_finetuned.keras",
        custom_objects={
            "preprocess_input": preprocess_input
        }
    )


model = load_model()

class_names = ["Apparel", "Electronics", "Home"]


# =====================================================
# 4. BUILD FEATURE EXTRACTOR
# =====================================================

@st.cache_resource
def build_feature_extractor():

    # Create a fresh symbolic input
    feature_input = tf.keras.Input(
        shape=(224, 224, 3),
        name="feature_input"
    )

    x = feature_input

    # Pass the input through the original model layers
    # and stop at the Global Average Pooling layer.
    for layer in model.layers:

        x = layer(x, training=False)

        if layer.name == "global_average_pooling2d_1":
            break

    if layer.name != "global_average_pooling2d_1":
        raise ValueError(
            "Could not find the Global Average Pooling layer."
        )

    extractor = tf.keras.Model(
        inputs=feature_input,
        outputs=x,
        name="product_feature_extractor"
    )

    return extractor


# =====================================================
# 5. LOAD UNKNOWN DETECTION ARTIFACTS
# =====================================================

@st.cache_resource
def load_detection_resources():

    artifact_path = os.path.join(
        "artifacts",
        "unknown_detection_artifacts.npz"
    )

    if not os.path.exists(artifact_path):
        return None, None, None

    with np.load(artifact_path) as data:

        class_prototypes = data["class_prototypes"].copy()

        distance_threshold = float(
            data["distance_threshold"]
        )

        artifact_class_names = data["class_names"].tolist()

    if artifact_class_names != class_names:
        raise ValueError(
            "Artifact class names do not match the classifier."
        )

    if class_prototypes.shape != (3, 1280):
        raise ValueError(
            "Unexpected class prototype shape: "
            f"{class_prototypes.shape}"
        )

    feature_extractor = build_feature_extractor()

    return (
        class_prototypes,
        distance_threshold,
        feature_extractor
    )


class_prototypes, distance_threshold, feature_extractor = (
    load_detection_resources()
)


# =====================================================
# 6. SESSION STATE
# =====================================================

if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []

if "processed_uploads" not in st.session_state:
    st.session_state["processed_uploads"] = set()


# =====================================================
# 7. SAVE PREDICTION HISTORY
# =====================================================

def save_prediction(filename, image_bytes, predicted_class, confidence):

    image_hash = hashlib.md5(image_bytes).hexdigest()

    if image_hash not in st.session_state["processed_uploads"]:

        st.session_state["prediction_history"].append({
            "Image": filename,
            "Category": predicted_class,
            "Confidence": f"{confidence:.2f}%",
            "Date & Time": datetime.now().strftime(
                "%d-%m-%Y %H:%M:%S"
            )
        })

        st.session_state["processed_uploads"].add(image_hash)


# =====================================================
# 8. IMAGE PREPROCESSING
# =====================================================

def prepare_image(image_bytes):

    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    original_image = np.array(image)

    resized_image = image.resize((224, 224))

    image_array = np.array(
        resized_image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return original_image, image_array


# =====================================================
# 9. CLASSIFICATION
# =====================================================

def predict_product(image_array):

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(predictions))

    predicted_class = class_names[predicted_index]

    confidence = float(
        predictions[predicted_index] * 100
    )

    return predictions, predicted_class, confidence


# =====================================================
# 10. UNKNOWN PRODUCT DETECTION
# =====================================================

def detect_unknown_product(image_array):

    if feature_extractor is None or class_prototypes is None:
        raise RuntimeError(
            "Unknown detection resources are unavailable."
        )

    features = feature_extractor.predict(
        image_array,
        verbose=0
    )[0]

    feature_norm = np.linalg.norm(features)

    prototype_norms = np.linalg.norm(
        class_prototypes,
        axis=1
    )

    denominator = (
        feature_norm * prototype_norms
    ) + 1e-10

    similarities = np.sum(
        class_prototypes * features,
        axis=1
    ) / denominator

    distances = 1 - similarities

    nearest_index = int(np.argmin(distances))

    nearest_class = class_names[nearest_index]

    nearest_distance = float(distances[nearest_index])

    predictions, predicted_class, confidence = (
        predict_product(image_array)
    )

    confidence_pass = confidence >= 80.0

    distance_pass = (
        nearest_distance <= distance_threshold
    )

    is_likely_supported = (
        confidence_pass and distance_pass
    )

    return {
        "predictions": predictions,
        "predicted_class": predicted_class,
        "confidence": confidence,
        "nearest_class": nearest_class,
        "nearest_distance": nearest_distance,
        "confidence_pass": confidence_pass,
        "distance_pass": distance_pass,
        "is_likely_supported": is_likely_supported
    }


# =====================================================
# 11. GRAD-CAM GENERATION
# =====================================================

def generate_gradcam(image_array, original_image):

    base_model = model.get_layer(
        "mobilenetv2_1.00_224"
    )

    last_conv_layer = base_model.get_layer("Conv_1")

    grad_base_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=[
            last_conv_layer.output,
            base_model.output
        ]
    )

    preprocess_layer = model.layers[0]

    gap_layer = model.get_layer(
        "global_average_pooling2d_1"
    )

    dropout_layer = model.get_layer(
        "dropout_layer"
    )

    classifier_layer = model.get_layer(
        "output_classifier"
    )

    with tf.GradientTape() as tape:

        input_tensor = tf.cast(
            image_array,
            tf.float32
        )

        processed_image = preprocess_layer(
            input_tensor
        )

        conv_outputs, base_features = grad_base_model(
            processed_image,
            training=False
        )

        x = gap_layer(base_features)

        x = dropout_layer(
            x,
            training=False
        )

        predictions = classifier_layer(x)

        predicted_index = tf.argmax(predictions[0])

        class_score = predictions[:, predicted_index]

    grads = tape.gradient(
        class_score,
        conv_outputs
    )

    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )

    feature_maps = conv_outputs[0]

    heatmap = tf.reduce_sum(
        feature_maps * pooled_grads,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) +
        tf.keras.backend.epsilon()
    )

    heatmap = heatmap.numpy()

    height, width = original_image.shape[:2]

    heatmap_resized = cv2.resize(
        heatmap,
        (width, height)
    )

    heatmap_uint8 = np.uint8(
        255 * heatmap_resized
    )

    heatmap_colored = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    heatmap_colored = cv2.cvtColor(
        heatmap_colored,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        original_image,
        0.6,
        heatmap_colored,
        0.4,
        0
    )

    return heatmap_colored, overlay


# =====================================================
# 12. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("🛍️ Product AI Studio")

st.sidebar.caption(
    "AI-Powered E-Commerce Image Classification"
)

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Classify Image",
        "Detection Lab",
        "Grad-CAM Analysis",
        "Prediction History"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Powered by MobileNetV2 and TensorFlow"
)


# =====================================================
# 13. OVERVIEW
# =====================================================

if page == "Overview":

    st.title("Product AI Studio")

    st.write(
        "An intelligent product image classification "
        "system using deep learning and transfer learning."
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Model", "MobileNetV2")
    col2.metric("Input Size", "224 × 224")
    col3.metric("Categories", "3")
    col4.metric("Test Accuracy", "77.50%")

    st.subheader("Project Capabilities")

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("""
        ### 🖼️ Product Classification

        Upload product images and predict their category.

        ### 📊 Prediction Probabilities

        View the model's confidence for all three categories.

        ### 🧪 Unknown Product Screening

        Experimentally screen images that may fall outside
        the supported categories.
        """)

    with c2:

        st.markdown("""
        ### 🔍 Grad-CAM Analysis

        Visualize image regions influencing the prediction.

        ### 📜 Prediction History

        Review previous predictions during the current session.
        """)

    st.divider()

    st.subheader("Supported Categories")

    a, b, c = st.columns(3)

    a.info("👕 Apparel")
    b.info("💻 Electronics")
    c.info("🏠 Home")


# =====================================================
# 14. CLASSIFY IMAGE
# =====================================================

elif page == "Classify Image":

    st.title("Product Image Classification")

    st.write(
        "Upload an image to classify it into one of "
        "the three supported product categories."
    )

    uploaded_file = st.file_uploader(
        "Upload Product Image",
        type=["jpg", "jpeg", "png"],
        key="classification_upload"
    )

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        original_image, image_array = prepare_image(
            image_bytes
        )

        st.image(
            original_image,
            caption="Uploaded Product Image",
            width=350
        )

        if st.button("Predict Product Category"):

            predictions, predicted_class, confidence = (
                predict_product(image_array)
            )

            save_prediction(
                uploaded_file.name,
                image_bytes,
                predicted_class,
                confidence
            )

            st.success(
                f"Predicted Category: {predicted_class}"
            )

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.subheader("Category Probabilities")

            probability_df = pd.DataFrame({
                "Category": class_names,
                "Probability (%)": predictions * 100
            })

            st.bar_chart(
                probability_df.set_index("Category")
            )


# =====================================================
# 15. DETECTION LAB
# =====================================================

elif page == "Detection Lab":

    st.title("Detection Lab")

    st.write(
        "Experiment with screening images that may not belong "
        "to the three supported product categories."
    )

    st.info(
        "This is an experimental screening system. "
        "It may flag some valid products as unknown or uncertain."
    )

    st.markdown("""
    **Supported categories**

    - Apparel
    - Electronics
    - Home
    """)

    st.divider()

    st.subheader("Unknown Product Screening")

    if class_prototypes is None or feature_extractor is None:

        st.error(
            "Detection artifacts could not be loaded."
        )

        st.warning(
            "Check that this file exists: "
            "artifacts/unknown_detection_artifacts.npz"
        )

    else:

        st.success(
            "Detection artifacts loaded successfully."
        )

        uploaded_file = st.file_uploader(
            "Upload an image for unknown-product screening",
            type=["jpg", "jpeg", "png"],
            key="unknown_detection_upload"
        )

        if uploaded_file is not None:

            image_bytes = uploaded_file.getvalue()

            original_image, image_array = prepare_image(
                image_bytes
            )

            st.image(
                original_image,
                caption="Uploaded Image",
                width=350
            )

            if st.button("Run Unknown Product Detection"):

                try:

                    with st.spinner(
                        "Analyzing image features..."
                    ):

                        result = detect_unknown_product(
                            image_array
                        )

                        save_prediction(
                            uploaded_file.name,
                            image_bytes,
                            result["predicted_class"],
                            result["confidence"]
                        )

                    st.divider()

                    st.subheader("Screening Result")

                    if result["is_likely_supported"]:

                        st.success(
                            "Likely belongs to a supported category"
                        )

                    else:

                        st.warning(
                            "Potentially Unknown or Uncertain Image"
                        )

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Model Prediction",
                        result["predicted_class"]
                    )

                    col2.metric(
                        "Model Confidence",
                        f'{result["confidence"]:.2f}%'
                    )

                    st.subheader("Feature Similarity Analysis")

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Nearest Prototype",
                        result["nearest_class"]
                    )

                    col2.metric(
                        "Cosine Distance",
                        f'{result["nearest_distance"]:.4f}'
                    )

                    st.caption(
                        f"Distance threshold: {distance_threshold:.4f}"
                    )

                    st.divider()

                    st.subheader("Screening Checks")

                    if result["confidence_pass"]:

                        st.success(
                            "Confidence check passed: "
                            "prediction confidence is at least 80%."
                        )

                    else:

                        st.warning(
                            "Confidence check failed: "
                            "prediction confidence is below 80%."
                        )

                    if result["distance_pass"]:

                        st.success(
                            "Feature-distance check passed: "
                            "image is within the prototype threshold."
                        )

                    else:

                        st.warning(
                            "Feature-distance check failed: "
                            "image is beyond the prototype threshold."
                        )

                    st.divider()

                    st.subheader("Category Probabilities")

                    probability_df = pd.DataFrame({
                        "Category": class_names,
                        "Probability (%)": (
                            result["predictions"] * 100
                        )
                    })

                    st.bar_chart(
                        probability_df.set_index("Category")
                    )

                    st.divider()

                    st.subheader("How to Interpret This Result")

                    st.markdown("""
                    - **Confidence check:** Examines the highest
                      probability produced by the classifier.
                    - **Feature-distance check:** Compares the
                      extracted image features with the learned
                      class prototypes.
                    - **Combined decision:** An image is marked
                      as likely supported only when both checks pass.

                    These checks are experimental. The model can
                    still accept an unknown image or reject a valid
                    product. The result should not be treated as
                    a definitive identification.
                    """)

                except Exception as e:

                    st.error(
                        f"Unknown-product screening failed: {e}"
                    )


# =====================================================
# 16. GRAD-CAM ANALYSIS
# =====================================================

elif page == "Grad-CAM Analysis":

    st.title("Grad-CAM Analysis")

    st.write(
        "Understand which image regions influenced the "
        "MobileNetV2 classification decision."
    )

    st.info(
        "Grad-CAM creates a visual heatmap using gradients "
        "from the model's final convolutional layer."
    )

    uploaded_file = st.file_uploader(
        "Upload an image for Grad-CAM analysis",
        type=["jpg", "jpeg", "png"],
        key="gradcam_upload"
    )

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        original_image, image_array = prepare_image(
            image_bytes
        )

        st.image(
            original_image,
            caption="Uploaded Image",
            width=350
        )

        if st.button("Generate Grad-CAM Analysis"):

            try:

                with st.spinner(
                    "Generating Grad-CAM heatmap..."
                ):

                    predictions, predicted_class, confidence = (
                        predict_product(image_array)
                    )

                    heatmap, overlay = generate_gradcam(
                        image_array,
                        original_image
                    )

                    save_prediction(
                        uploaded_file.name,
                        image_bytes,
                        predicted_class,
                        confidence
                    )

                st.success(
                    "Grad-CAM analysis completed!"
                )

                st.subheader("Model Prediction")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Predicted Category",
                    predicted_class
                )

                col2.metric(
                    "Confidence",
                    f"{confidence:.2f}%"
                )

                st.divider()

                st.subheader("Visual Explanation")

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.image(
                        original_image,
                        caption="Original Image",
                        use_container_width=True
                    )

                with col2:

                    st.image(
                        heatmap,
                        caption="Grad-CAM Heatmap",
                        use_container_width=True
                    )

                with col3:

                    st.image(
                        overlay,
                        caption="Grad-CAM Overlay",
                        use_container_width=True
                    )

                st.divider()

                st.subheader("Prediction Probabilities")

                probability_df = pd.DataFrame({
                    "Category": class_names,
                    "Probability (%)": predictions * 100
                })

                st.bar_chart(
                    probability_df.set_index("Category")
                )

                st.subheader("How to Interpret the Heatmap")

                st.markdown("""
                - **Red/yellow regions:** Areas with stronger
                  positive influence on the selected class score.
                - **Blue regions:** Areas with comparatively
                  lower activation in the displayed heatmap.
                - **Overlay:** Combines the original image and
                  heatmap to show the highlighted regions.

                Grad-CAM is a visual explanation technique.
                It does not prove that the model is reasoning
                correctly or that every highlighted region is
                essential to the prediction.
                """)

            except Exception as e:

                st.error(
                    f"Grad-CAM could not be generated: {e}"
                )

                st.warning(
                    "Please share the complete error message "
                    "before making further changes."
                )


# =====================================================
# 17. PREDICTION HISTORY
# =====================================================

elif page == "Prediction History":

    st.title("Prediction History")

    st.write(
        "Review product images classified during the current session."
    )

    history = st.session_state["prediction_history"]

    if len(history) > 0:

        df = pd.DataFrame(history)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.metric(
            "Total Predictions",
            len(history)
        )

        csv_data = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Prediction History",
            data=csv_data,
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History"):

            st.session_state["prediction_history"] = []

            st.session_state["processed_uploads"] = set()

            st.rerun()

    else:

        st.info(
            "No predictions available yet. "
            "Classify an image to create prediction history."
        )


# =====================================================
# 18. FOOTER
# =====================================================

st.sidebar.divider()

st.sidebar.caption(
    "AI-Powered E-Commerce Product Image Classification"
)
