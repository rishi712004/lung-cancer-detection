import sys
import os

# Fix module path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# -------- FIX: Install torch at runtime (for Streamlit Cloud) --------
import subprocess

try:
    import torch
except:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install",
        "torch==2.2.2", "torchvision==0.17.2"
    ])
    import torch

# -------- NORMAL IMPORTS --------
import streamlit as st
from PIL import Image
from torchvision import transforms
import numpy as np

from models.resnet_model import get_resnet_model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------- LOAD MODEL --------
@st.cache_resource
def load_model():
    model = get_resnet_model(num_classes=3)

    model_path = os.path.join(os.path.dirname(__file__), "..", "models", "resnet_best.pth")

    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

model = load_model()

# -------- CLASS NAMES --------
classes = [
    "Lung Adenocarcinoma",
    "Normal Lung",
    "Lung Squamous Cell Carcinoma"
]

# -------- TRANSFORM --------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -------- UI --------
st.set_page_config(page_title="Lung Cancer Detection", layout="centered")

st.title("🫁 Lung Cancer Detection")
st.markdown("Upload a histopathology image to classify lung cancer type.")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    # -------- PREDICTION --------
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    predicted_class = classes[predicted.item()]
    confidence_score = confidence.item() * 100

    # -------- OUTPUT --------
    st.success(f"Prediction: {predicted_class}")
    st.info(f"Confidence: {confidence_score:.2f}%")

    # -------- PROBABILITIES --------
    st.subheader("Class Probabilities")
    for i, cls in enumerate(classes):
        st.write(f"{cls}: {probabilities[0][i].item()*100:.2f}%")
