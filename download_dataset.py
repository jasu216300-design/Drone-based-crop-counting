import os

print("Downloading dataset...")

os.system("kaggle datasets download -d ziya07/uav-based-agricultural-image-dataset")
os.system("mkdir dataset")
os.system("unzip uav-based-agricultural-image-dataset.zip -d dataset")

print("Dataset downloaded successfully!")