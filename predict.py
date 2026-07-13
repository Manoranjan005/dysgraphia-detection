import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# ==========================
# Configuration
# ==========================

MODEL_PATH = "models/best_model.pth"

CLASS_NAMES = ["dysgraphia", "normal"]

IMAGE_SIZE = 224

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================
# Load Model
# ==========================

weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

num_features = model.fc.in_features
model.fc = nn.Linear(num_features, len(CLASS_NAMES))

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# ==========================
# Image Transform
# ==========================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ==========================
# Get Image Path
# ==========================

image_path = input("Enter image path: ")

image = Image.open(image_path).convert("RGB")

image = transform(image)

image = image.unsqueeze(0).to(device)

# ==========================
# Prediction
# ==========================

with torch.no_grad():

    outputs = model(image)

    probabilities = torch.softmax(outputs, dim=1)

    confidence, prediction = torch.max(probabilities, 1)

predicted_class = CLASS_NAMES[prediction.item()]

print("\nPrediction :", predicted_class)
print(f"Confidence : {confidence.item()*100:.2f}%")