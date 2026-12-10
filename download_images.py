import kagglehub
import shutil
import os

print("Downloading PlantVillage images...")

path = kagglehub.dataset_download("emmarex/plantdisease")

print("Downloaded to:", path)

destination = os.path.join(os.getcwd(), "dataset")

if os.path.exists(destination):
    shutil.rmtree(destination)

shutil.copytree(path, destination)

print("PlantVillage images copied successfully!")
print("Dataset location:", destination)
