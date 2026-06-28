from tensorflow.keras.models import load_model
import streamlit as st

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(to right, #1e1e2f, #2c3e50);
        color: white;
    }

    h1, h2, h3, h4, h5, h6, p {
        color: white !important;
    }

    .stApp h1 {
        color: #00ffcc !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)
from PIL import Image
import numpy as np

model = load_model("crop_disease_model.h5")

class_names = [
"Potato_Early_blight",
"Potato_Late_blight",
"Potato_healthy",
"Tomato_Bacterial_spot",
"Tomato_Early_blight",
"Tomato_Late_blight",
"Tomato_Leaf_Mold",
"Tomato_Septoria_leaf_spot",
"Tomato_Spider_mites",
"Tomato_Target_Spot",
"Tomato_Mosaic_virus",
"Tomato_YellowLeaf_Curl_Virus",
"Tomato_healthy"
]

st.title("AI-Based Crop Disease Detection and Advisory System")

uploaded_file = st.file_uploader(
"Upload a leaf image",
type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Leaf")

    img = image.resize((128, 128))
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    st.write("Prediction array:", prediction)

    st.write("Raw Prediction:", prediction)

    predicted_index = np.argmax(prediction)
    st.write("Predicted Index:", predicted_index)

    predicted_class = class_names[predicted_index]
    confidence = float(np.max(prediction) * 100)

    st.subheader("Disease Detection Result")
    st.success(f"Predicted Disease: {predicted_class}")

    st.subheader("AI Confidence")
    st.progress(int(confidence))
    st.write(f"Confidence: {confidence:.2f}%")
    st.subheader("Disease Severity")

    if confidence >= 90:
        st.error("High Severity")
    elif confidence >= 70:
        st.warning("Medium Severity")
    else:
        st.success("Low Severity")

    st.subheader("Crop Information")

    if "Potato" in predicted_class:
        st.write("Crop: Potato")
    elif "Tomato" in predicted_class:
        st.write("Crop: Tomato")

    st.subheader("Advisory")

    if "healthy" in predicted_class.lower():
        st.success("Crop is healthy. No treatment needed.")
    elif "early_blight" in predicted_class.lower():
        st.warning("Early blight detected. Remove infected leaves and apply fungicide.")
    elif "late_blight" in predicted_class.lower():
        st.warning("Late blight detected. Use copper-based fungicide immediately.")
    else:
        st.info("Disease detected. Consult agricultural expert.")

    st.subheader("Prevention Tips")

    if "healthy" in predicted_class.lower():
        st.write("• Continue regular monitoring")
        st.write("• Maintain soil health")
    else:
        st.write("• Remove infected leaves")
        st.write("• Avoid overwatering")
        st.write("• Use fungicide when needed")
        st.write("• Maintain plant spacing")