import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# ==============================
# Configuration
# ==============================

TRAIN_DIR = "data/train"
VAL_DIR = "data/val"

MODEL_DIR = "models"
OUTPUT_DIR = "outputs"

BATCH_SIZE = 16
NUM_EPOCHS = 20
LEARNING_RATE = 0.0001
IMAGE_SIZE = 224

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================
# Device
# ==============================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using Device:", device)

# ==============================
# Image Transformations
# ==============================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

# ==============================
# Load Dataset
# ==============================

train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
val_dataset = datasets.ImageFolder(VAL_DIR, transform=val_transform)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("\nClasses:")
print(train_dataset.classes)

# ==============================
# Load ResNet18
# ==============================

weights = models.ResNet18_Weights.DEFAULT

model = models.resnet18(weights=weights)

num_features = model.fc.in_features

model.fc = nn.Linear(num_features, len(train_dataset.classes))

model = model.to(device)

# ==============================
# Loss & Optimizer
# ==============================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# ==============================
# Training
# ==============================

best_accuracy = 0

train_loss_history = []
val_loss_history = []

train_acc_history = []
val_acc_history = []

best_weights = copy.deepcopy(model.state_dict())

for epoch in range(NUM_EPOCHS):

    print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")

    ############################
    # TRAIN
    ############################

    model.train()

    train_loss = 0
    train_correct = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        train_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, 1)

        train_correct += (predicted == labels).sum().item()

    epoch_train_loss = train_loss / len(train_dataset)
    epoch_train_acc = train_correct / len(train_dataset)

    ############################
    # VALIDATION
    ############################

    model.eval()

    val_loss = 0
    val_correct = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)

            val_correct += (predicted == labels).sum().item()

    epoch_val_loss = val_loss / len(val_dataset)
    epoch_val_acc = val_correct / len(val_dataset)

    train_loss_history.append(epoch_train_loss)
    val_loss_history.append(epoch_val_loss)

    train_acc_history.append(epoch_train_acc)
    val_acc_history.append(epoch_val_acc)

    print(f"Train Loss : {epoch_train_loss:.4f}")
    print(f"Train Acc  : {epoch_train_acc:.4f}")

    print(f"Val Loss   : {epoch_val_loss:.4f}")
    print(f"Val Acc    : {epoch_val_acc:.4f}")

    if epoch_val_acc > best_accuracy:

        best_accuracy = epoch_val_acc

        best_weights = copy.deepcopy(model.state_dict())

        torch.save(
            model.state_dict(),
            os.path.join(MODEL_DIR, "best_model.pth")
        )

        print("Best Model Saved")

# ==============================
# Save Final Model
# ==============================

model.load_state_dict(best_weights)

torch.save(
    model.state_dict(),
    os.path.join(MODEL_DIR, "final_model.pth")
)

print("\nTraining Finished")
print("Best Validation Accuracy:", best_accuracy)

# ==============================
# Accuracy Plot
# ==============================

plt.figure(figsize=(8,5))

plt.plot(train_acc_history, label="Train Accuracy")
plt.plot(val_acc_history, label="Validation Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.savefig(os.path.join(OUTPUT_DIR, "accuracy.png"))

plt.close()

# ==============================
# Loss Plot
# ==============================

plt.figure(figsize=(8,5))

plt.plot(train_loss_history, label="Train Loss")
plt.plot(val_loss_history, label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.savefig(os.path.join(OUTPUT_DIR, "loss.png"))

plt.close()

print("Plots Saved Successfully")