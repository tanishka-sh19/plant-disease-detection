import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
import shutil

# Original dataset
dataset_path = "dataset/PlantVillage"

# Classes we want
classes = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Tomato_Early_blight",
    "Tomato_healthy"
]

# Create selected dataset
selected_path = "dataset/selected"
os.makedirs(selected_path, exist_ok=True)

print("Preparing selected dataset...")

for class_name in classes:
    source = os.path.join(dataset_path, class_name)
    destination = os.path.join(selected_path, class_name)

    if not os.path.exists(destination):
        shutil.copytree(source, destination)
        print("Copied:", class_name)

print("Dataset preparation complete!")

# Image settings
IMG_SIZE = (128, 128)
BATCH_SIZE = 16

# Data preparation
datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    selected_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

validation_data = datagen.flow_from_directory(
    selected_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)

# CNN model
model = models.Sequential([
    layers.Input(shape=(128, 128, 3)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),

    layers.Dense(6, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Train the model
print("Starting training...")

history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=10
)

# Save model
os.makedirs("model", exist_ok=True)

model.save("model/plant_disease_model.keras")

print("Training completed!")
print("Model saved to model/plant_disease_model.keras")
