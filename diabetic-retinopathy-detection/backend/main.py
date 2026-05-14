import io
import os
import torch
import torch.nn as nn
from PIL import Image

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from torchvision import models, transforms


# ---------------------------------------------------
# FastAPI App
# ---------------------------------------------------
app = FastAPI(
    title="AI-Based Diabetic Retinopathy Detection API"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------
# Device
# ---------------------------------------------------
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)


# ---------------------------------------------------
# Paths (IMPORTANT FIX 🔥)
# ---------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RESNET_PATH = os.path.join(BASE_DIR, "resnet_dr_model.pth")
EFFICIENT_PATH = os.path.join(BASE_DIR, "efficient_dr_model.pth")


# ---------------------------------------------------
# Transform
# ---------------------------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# ---------------------------------------------------
# Load Models
# ---------------------------------------------------
def load_models():

    # ResNet
    resnet = models.resnet50(weights=None)
    resnet.fc = nn.Linear(resnet.fc.in_features, 5)
    resnet.load_state_dict(torch.load(RESNET_PATH, map_location=device))
    resnet.to(device)
    resnet.eval()

    # EfficientNet
    efficient = models.efficientnet_b0(weights=None)
    efficient.classifier[1] = nn.Linear(
        efficient.classifier[1].in_features, 5
    )
    efficient.load_state_dict(torch.load(EFFICIENT_PATH, map_location=device))
    efficient.to(device)
    efficient.eval()

    return resnet, efficient


resnet_model, efficient_model = load_models()


# ---------------------------------------------------
# Labels
# ---------------------------------------------------
labels_map = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR"
}


# ---------------------------------------------------
# Prediction Logic
# ---------------------------------------------------
def predict(image, model_choice="ensemble"):

    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():

        if model_choice == "resnet":
            outputs = resnet_model(image)

        elif model_choice == "efficientnet":
            outputs = efficient_model(image)

        else:
            # Ensemble
            out1 = resnet_model(image)
            out2 = efficient_model(image)
            outputs = (out1 + out2) / 2

        probs = torch.softmax(outputs, dim=1)

        confidence = torch.max(probs).item()
        pred = torch.argmax(probs, dim=1).item()

    return pred, confidence


# ---------------------------------------------------
# Root
# ---------------------------------------------------
@app.get("/")
def home():
    return {"message": "API Running 🚀"}


# ---------------------------------------------------
# Predict Endpoint (UPDATED 🔥)
# ---------------------------------------------------
@app.post("/predict")
async def predict_dr(
    file: UploadFile = File(...),
    model: str = Form("ensemble"),
    threshold: float = Form(0.5)
):

    contents = await file.read()

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except:
        return {"error": "Invalid image"}

    pred, confidence = predict(image, model)

    diagnosis = labels_map[pred]

    # Apply threshold
    if confidence < threshold:
        diagnosis = "Uncertain - Low Confidence"

    # Recommendation
    if pred == 0:
        recommendation = "No DR detected. Maintain regular checkups."
    elif pred == 1:
        recommendation = "Mild DR detected. Consult doctor soon."
    else:
        recommendation = "Serious DR detected. Immediate medical attention required."

    return {
        "diagnosis": diagnosis,
        "confidence": round(confidence * 100, 2),
        "recommendation": recommendation
    }