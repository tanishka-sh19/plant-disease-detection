from datasets import load_dataset

print("Downloading PlantVillage dataset...")

dataset = load_dataset(
    "mohanty/PlantVillage",
    revision="refs/convert/parquet"
)

print("Dataset downloaded successfully!")
print(dataset)