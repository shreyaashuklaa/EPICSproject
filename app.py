import os
import json
import traceback
import numpy as np
from flask import Flask, request, jsonify, render_template
from PIL import Image

# ===== TensorFlow (Soil Model) =====
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input

# ===== Crop Model =====
import joblib

# ===== PyTorch (Disease Model) =====
import torch
import torchvision.transforms as transforms

# ==============================
app = Flask(__name__)

# ==============================
# PATHS
# ==============================
SOIL_MODEL_DIR = "models/saved_model_effnet"
SOIL_LABELS_PATH = "models/labels.json"

CROP_MODEL_PATH = "models/crop_model.pkl"
CROP_LABEL_PATH = "models/crop_label_encoder.pkl"

DISEASE_MODEL_PATH = "models/disease/plant-disease-model-complete.pth"
DISEASE_LABELS_PATH = "models/disease/disease_labels.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==============================
# LOAD MODELS
# ==============================

print("[INFO] Loading soil model...")
soil_model = load_model(SOIL_MODEL_DIR)
print("[INFO] Soil model loaded.")

print("[INFO] Loading crop model...")
crop_model = joblib.load(CROP_MODEL_PATH)
crop_encoder = joblib.load(CROP_LABEL_PATH)
print("[INFO] Crop model loaded.")

print("[INFO] Loading disease model...")
disease_model = torch.load(DISEASE_MODEL_PATH, map_location=DEVICE)
disease_model.to(DEVICE)
disease_model.eval()
print("[INFO] Disease model loaded.")

# Load labels
with open(SOIL_LABELS_PATH) as f:
    soil_labels = json.load(f)

with open(DISEASE_LABELS_PATH) as f:
    disease_labels = json.load(f)

print("Disease Classes:", len(disease_labels))

# ==============================
# IMAGE PREPROCESS
# ==============================
def preprocess_image(img):
    img = img.resize((224, 224))
    img = np.array(img)
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    return img

# PyTorch transform
disease_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ==============================
# ROUTES
# ==============================

@app.route("/")
def home():
    return render_template("index.html")

# ==============================
# SOIL PREDICTION
# ==============================
@app.route("/predict_soil", methods=["POST"])
def predict_soil():
    try:
        file = request.files["image"]
        img = Image.open(file).convert("RGB")

        img = preprocess_image(img)
        preds = soil_model.predict(img)

        label = soil_labels[np.argmax(preds)]

        return jsonify({"soil": label})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)})

# ==============================
# CROP PREDICTION
# ==============================
@app.route("/predict_crop", methods=["POST"])
def predict_crop():
    try:
        data = request.json

        features = np.array([[
            data["N"], data["P"], data["K"],
            data["temperature"], data["humidity"],
            data["ph"], data["rainfall"]
        ]])

        pred = crop_model.predict(features)
        label = crop_encoder.inverse_transform(pred)[0]

        return jsonify({"crop": label})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)})

# ==============================
# DISEASE PREDICTION
# ==============================
@app.route("/predict_disease", methods=["POST"])
def predict_disease():
    try:
        file = request.files["image"]
        img = Image.open(file).convert("RGB")

        img = disease_transform(img)
        img = img.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = disease_model(img)
            _, predicted = torch.max(outputs, 1)

        label = disease_labels[predicted.item()]

        return jsonify({"disease": label})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)})

# ==============================
# RUN
# ==============================
if __name__ == "__main__":
    app.run(debug=True)