from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import io

app = FastAPI(title="Plant Disease Detection")

# Load trained model
MODEL_PATH = "model/plant_disease_model.keras"
model = load_model(MODEL_PATH)

# Classes used during training
class_names = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Tomato_Early_blight",
    "Tomato_healthy"
]

# Disease information
disease_info = {

    "Pepper__bell___Bacterial_spot": {
        "name": "Pepper Bell Bacterial Spot",
        "description": "A bacterial disease that causes dark spots and lesions on pepper leaves.",
        "symptoms": "Small dark spots, yellowing around lesions and damaged leaf areas.",
        "prevention": "Avoid overhead watering and maintain good air circulation.",
        "treatment": "Remove badly affected leaves and keep the growing area clean."
    },

    "Pepper__bell___healthy": {
        "name": "Pepper Bell Healthy",
        "description": "The uploaded pepper leaf appears healthy.",
        "symptoms": "No major visible disease symptoms detected.",
        "prevention": "Continue proper watering, sunlight and regular plant care.",
        "treatment": "No disease treatment is required."
    },

    "Potato___Early_blight": {
        "name": "Potato Early Blight",
        "description": "A fungal disease that commonly affects potato leaves.",
        "symptoms": "Dark spots and concentric ring patterns may appear on older leaves.",
        "prevention": "Maintain good air circulation and avoid prolonged leaf wetness.",
        "treatment": "Remove affected leaves and maintain proper plant hygiene."
    },

    "Potato___Late_blight": {
        "name": "Potato Late Blight",
        "description": "A serious disease that can affect potato leaves and stems.",
        "symptoms": "Dark irregular patches and rapid browning of affected leaf areas.",
        "prevention": "Avoid prolonged leaf wetness and monitor plants regularly.",
        "treatment": "Remove affected plant material and separate severely affected plants."
    },

    "Tomato_Early_blight": {
        "name": "Tomato Early Blight",
        "description": "A common fungal disease affecting tomato leaves.",
        "symptoms": "Dark spots, yellowing and characteristic ring-like patterns on leaves.",
        "prevention": "Improve air circulation and avoid watering directly onto leaves.",
        "treatment": "Remove affected leaves and maintain good plant hygiene."
    },

    "Tomato_healthy": {
        "name": "Tomato Healthy",
        "description": "The uploaded tomato leaf appears healthy.",
        "symptoms": "No major visible disease symptoms detected.",
        "prevention": "Continue regular watering, adequate sunlight and proper plant care.",
        "treatment": "No disease treatment is required."
    }
}


@app.get("/", response_class=HTMLResponse)
async def home():

    with open(
        "templates/index.html",
        "r",
        encoding="utf-8"
    ) as file:

        return file.read()


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read()

    try:

        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

    except Exception:

        return {
            "error": "Invalid image file"
        }

    # Resize to model input size
    image = image.resize((128, 128))

    # Normalize image
    image_array = np.array(image) / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # Prediction
    predictions = model.predict(
        image_array,
        verbose=0
    )

    predicted_index = int(
        np.argmax(predictions[0])
    )

    confidence = float(
        predictions[0][predicted_index]
    ) * 100

    disease = class_names[predicted_index]

    info = disease_info[disease]

    return {

        "disease": info["name"],

        "confidence": round(
            confidence,
            2
        ),

        "description": info["description"],

        "symptoms": info["symptoms"],

        "prevention": info["prevention"],

        "treatment": info["treatment"],

        "advice": info["prevention"]
    }
