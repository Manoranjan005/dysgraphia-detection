
from flask import Flask, request, jsonify, render_template_string
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

app = Flask(__name__)

MODEL_PATH = "models/best_model.pth"
CLASS_NAMES = ["Dysgraphia", "Normal"]
IMAGE_SIZE = 224

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load trained model
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device, weights_only=True)
)

model.to(device)
model.eval()

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# Complete HTML, CSS and JavaScript
HTML = """
<!DOCTYPE html>
<html>
<head>
<title>Dysgraphia Detection AI</title>

<style>
* {
    margin: 0;
    padding: 0;
    box-sizing: border-box;
}

body {
    font-family: Arial, sans-serif;
    background: linear-gradient(135deg, #eef2ff, #dbeafe);
    min-height: 100vh;
    display: flex;
    justify-content: center;
    align-items: center;
    padding: 25px;
}

.container {
    background: white;
    width: 100%;
    max-width: 650px;
    padding: 40px;
    border-radius: 20px;
    box-shadow: 0 10px 35px rgba(0,0,0,0.1);
    text-align: center;
}

h1 {
    color: #3730a3;
    margin-bottom: 12px;
}

.subtitle {
    color: #64748b;
    margin-bottom: 30px;
}

.upload {
    border: 2px dashed #818cf8;
    border-radius: 15px;
    padding: 30px;
    background: #f8faff;
}

input {
    margin: 15px;
    max-width: 100%;
}

#preview {
    display: none;
    max-width: 100%;
    max-height: 280px;
    border-radius: 10px;
    margin: 20px auto;
}

button {
    background: #4f46e5;
    color: white;
    padding: 14px 30px;
    border: none;
    border-radius: 8px;
    font-size: 16px;
    cursor: pointer;
    margin-top: 15px;
}

button:hover {
    background: #3730a3;
}

button:disabled {
    opacity: 0.6;
    cursor: not-allowed;
}

#result {
    display: none;
    margin-top: 30px;
    text-align: left;
}

.prediction {
    background: #eef2ff;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    margin-bottom: 20px;
}

.prediction h2 {
    color: #3730a3;
    margin-bottom: 10px;
}

.confidence {
    color: #475569;
}

.bar-container {
    background: #e2e8f0;
    height: 15px;
    border-radius: 20px;
    overflow: hidden;
    margin: 10px 0 20px;
}

.bar {
    height: 100%;
    width: 0%;
    background: #4f46e5;
    transition: width 0.5s;
}

.label {
    display: flex;
    justify-content: space-between;
    color: #334155;
}

#loading {
    color: #4f46e5;
    margin-top: 20px;
}

.footer {
    margin-top: 25px;
    color: #94a3b8;
    font-size: 12px;
}
</style>
</head>

<body>

<div class="container">

    <h1>📝 Dysgraphia Detection</h1>

    <p class="subtitle">
        AI-powered handwriting analysis using ResNet18
    </p>

    <div class="upload">

        <h3>Upload Handwriting Image</h3>

        <input type="file" id="imageInput"
        accept=".jpg,.jpeg,.png">

        <br>

        <img id="preview" alt="Handwriting preview">

        <br>

        <button id="analyzeBtn" onclick="predictImage()">
            Analyze Handwriting
        </button>

    </div>

    <div id="loading"></div>

    <div id="result">

        <div class="prediction">
            <h2 id="prediction"></h2>
            <p class="confidence" id="confidence"></p>
        </div>

        <h3>Prediction Probabilities</h3>

        <br>

        <div class="label">
            <span>Dysgraphia</span>
            <span id="dysValue">0%</span>
        </div>

        <div class="bar-container">
            <div class="bar" id="dysBar"></div>
        </div>

        <div class="label">
            <span>Normal</span>
            <span id="normalValue">0%</span>
        </div>

        <div class="bar-container">
            <div class="bar" id="normalBar"></div>
        </div>

    </div>

    <div class="footer">
        Dysgraphia Detection System | Machine Learning Project
    </div>

</div>

<script>

const imageInput = document.getElementById("imageInput");

imageInput.addEventListener("change", function() {

    const file = this.files[0];

    if (file) {

        document.getElementById("preview").src =
            URL.createObjectURL(file);

        document.getElementById("preview").style.display = "block";

        document.getElementById("result").style.display = "none";
    }

});

async function predictImage() {

    const file = imageInput.files[0];

    if (!file) {
        alert("Please upload an image!");
        return;
    }

    const formData = new FormData();
    formData.append("image", file);

    const button = document.getElementById("analyzeBtn");

    button.disabled = true;

    document.getElementById("loading").innerText =
        "Analyzing handwriting... Please wait.";

    document.getElementById("result").style.display = "none";

    try {

        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed");
        }

        document.getElementById("prediction").innerText =
            "Prediction: " + data.prediction;

        document.getElementById("confidence").innerText =
            "Confidence: " + data.confidence + "%";

        const dys = data.probabilities.Dysgraphia;
        const normal = data.probabilities.Normal;

        document.getElementById("dysValue").innerText =
            dys + "%";

        document.getElementById("normalValue").innerText =
            normal + "%";

        document.getElementById("dysBar").style.width =
            dys + "%";

        document.getElementById("normalBar").style.width =
            normal + "%";

        document.getElementById("result").style.display = "block";

    } catch(error) {

        alert(error.message);

    }

    finally {

        button.disabled = false;

        document.getElementById("loading").innerText = "";

    }

}

</script>

</body>
</html>
"""

@app.route("/")
def home():
    return render_template_string(HTML)


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({"error": "Please upload an image"}), 400

    try:
        image = Image.open(request.files["image"]).convert("RGB")

        img = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():

            output = model(img)

            probabilities = torch.softmax(output, dim=1)

            confidence, prediction = torch.max(probabilities, 1)

        return jsonify({
            "prediction": CLASS_NAMES[prediction.item()],
            "confidence": round(confidence.item() * 100, 2),
            "probabilities": {
                CLASS_NAMES[i]: round(
                    probabilities[0][i].item() * 100, 2
                )
                for i in range(2)
            }
        })

    except Exception:
        return jsonify({"error": "Unable to process image"}), 400


if __name__ == "__main__":
    app.run(debug=True)
