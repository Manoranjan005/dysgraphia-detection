import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image

from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    ConfusionMatrixDisplay
)

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# ==========================================================
# CONFIGURATION
# ==========================================================

TEST_DIR = "data/test"

MODEL_PATH = "models/best_model.pth"

OUTPUT_DIR = "outputs"

IMAGE_SIZE = 224

BATCH_SIZE = 16

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================================
# DEVICE
# ==========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nUsing Device:", device)

# ==========================================================
# IMAGE TRANSFORM
# ==========================================================

transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485,0.456,0.406],
        [0.229,0.224,0.225]
    )

])

# ==========================================================
# DATASET
# ==========================================================

test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = test_dataset.classes

print("\nDetected Classes")

print(class_names)

# ==========================================================
# LOAD MODEL
# ==========================================================

weights = models.ResNet18_Weights.DEFAULT

model = models.resnet18(weights=weights)

num_features = model.fc.in_features

model.fc = nn.Linear(
    num_features,
    len(class_names)
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.to(device)

model.eval()

# ==========================================================
# TESTING
# ==========================================================

y_true = []

y_pred = []

y_score = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        labels = labels.to(device)

        outputs = model(images)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        _, predicted = torch.max(
            outputs,
            1
        )

        y_true.extend(
            labels.cpu().numpy()
        )

        y_pred.extend(
            predicted.cpu().numpy()
        )

        y_score.extend(
            probabilities[:,1].cpu().numpy()
        )

# ==========================================================
# METRICS
# ==========================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred
)

recall = recall_score(
    y_true,
    y_pred
)

f1 = f1_score(
    y_true,
    y_pred
)

print("\n==============================")

print("Accuracy :", accuracy)

print("Precision:", precision)

print("Recall   :", recall)

print("F1 Score :", f1)

print("==============================")

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names
)

print(report)

with open(
    os.path.join(
        OUTPUT_DIR,
        "classification_report.txt"
    ),
    "w"
) as f:

    f.write(report)

# ==========================================================
# CONFUSION MATRIX
# ==========================================================

cm = confusion_matrix(
    y_true,
    y_pred
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "confusion_matrix.png"
    )
)

plt.close()

# ==========================================================
# ROC CURVE
# ==========================================================

fpr, tpr, threshold = roc_curve(
    y_true,
    y_score
)

roc_auc = auc(
    fpr,
    tpr
)

plt.figure(figsize=(6,6))

plt.plot(
    fpr,
    tpr,
    label=f"AUC = {roc_auc:.3f}"
)

plt.plot(
    [0,1],
    [0,1],
    "--"
)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.grid(True)

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "roc_curve.png"
    )
)

plt.close()

print("ROC AUC :", roc_auc)
# ==========================================================
# GRAD-CAM VISUALIZATION
# ==========================================================

print("\nGenerating Grad-CAM...")

# Get one image from the test dataset
image_tensor, label = test_dataset[0]

input_tensor = image_tensor.unsqueeze(0).to(device)

# ResNet18 last convolution layer
target_layers = [model.layer4[-1]]

cam = GradCAM(
    model=model,
    target_layers=target_layers
)

# Predict class
with torch.no_grad():

    output = model(input_tensor)

    probabilities = torch.softmax(output, dim=1)

    confidence, prediction = torch.max(probabilities, 1)

predicted_class = prediction.item()

targets = [ClassifierOutputTarget(predicted_class)]

# Generate CAM
grayscale_cam = cam(
    input_tensor=input_tensor,
    targets=targets
)

grayscale_cam = grayscale_cam[0]

# Convert tensor to image
image_np = image_tensor.permute(1, 2, 0).numpy()

# Undo normalization
mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])

image_np = image_np * std + mean
image_np = np.clip(image_np, 0, 1)

# Overlay heatmap
visualization = show_cam_on_image(
    image_np,
    grayscale_cam,
    use_rgb=True
)

plt.figure(figsize=(8,8))
plt.imshow(visualization)
plt.title(
    f"Prediction: {class_names[predicted_class]}\n"
    f"Confidence: {confidence.item()*100:.2f}%"
)
plt.axis("off")

gradcam_path = os.path.join(
    OUTPUT_DIR,
    "gradcam.png"
)

plt.savefig(
    gradcam_path,
    bbox_inches="tight"
)

plt.close()

print("Grad-CAM saved:", gradcam_path)

# ==========================================================
# SAVE METRICS
# ==========================================================

metrics_path = os.path.join(
    OUTPUT_DIR,
    "metrics.txt"
)

with open(metrics_path, "w") as f:

    f.write("Evaluation Results\n")
    f.write("=========================\n")
    f.write(f"Accuracy : {accuracy:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall   : {recall:.4f}\n")
    f.write(f"F1 Score : {f1:.4f}\n")
    f.write(f"AUC Score: {roc_auc:.4f}\n")

print("\nMetrics saved:", metrics_path)

print("\nEvaluation Completed Successfully!")