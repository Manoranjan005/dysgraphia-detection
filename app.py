import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# -----------------------
# Configuration
# -----------------------

MODEL_PATH = "models/best_model.pth"

IMAGE_SIZE = 224

CLASS_NAMES = ["dysgraphia", "normal"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------
# Load Model
# -----------------------

@st.cache_resource
def load_model():

    weights = models.ResNet18_Weights.DEFAULT

    model = models.resnet18(weights=weights)

    num_features = model.fc.in_features

    model.fc = nn.Linear(num_features, len(CLASS_NAMES))

    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device)
    )

    model.to(device)

    model.eval()

    return model


model = load_model()

# -----------------------
# Image Transform
# -----------------------

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485,0.456,0.406],
        [0.229,0.224,0.225]
    )
])

# -----------------------
# UI
# -----------------------

st.title("📝 Dysgraphia Detection")

st.write(
    "Upload a handwriting image to predict whether it belongs to the Dysgraphia or Normal class."
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg","jpeg","png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    img = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():

        output = model(img)

        probability = torch.softmax(output, dim=1)

        confidence, prediction = torch.max(probability, 1)

    predicted_class = CLASS_NAMES[prediction.item()]

    st.success(f"Prediction: {predicted_class}")

    st.info(
        f"Confidence: {confidence.item()*100:.2f}%"
    )

    st.subheader("Prediction Probabilities")

    st.write(
        {
            CLASS_NAMES[0]:
            float(probability[0][0]),

            CLASS_NAMES[1]:
            float(probability[0][1])
        }
    )