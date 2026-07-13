# ✍️ Dysgraphia Detection Web App

## 📌 Overview
This project is a machine learning-based web application designed to assist in the early detection of **Dysgraphia** — a learning disability that affects handwriting and fine motor writing skills. The app analyzes handwriting samples (images) and predicts the likelihood of dysgraphia-related patterns, helping educators, parents, and clinicians identify potential concerns early.

This tool is intended as a **screening aid**, not a clinical diagnostic replacement, and aims to make early identification more accessible.

---

## ✨ Features
- Handwriting image upload and analysis
- ML-based dysgraphia risk prediction
- Simple, accessible web interface
- Fast prediction turnaround
- Visual feedback on prediction confidence
- Easy-to-use for non-technical users (teachers, parents)

---

## 🛠️ Technologies Used

### Programming Language
- Python 3.x

### Frameworks & Libraries
- Streamlit
- PyTorch (ResNet-18 architecture)
- torchvision (pre-trained ResNet-18 weights, image transforms)
- OpenCV (image preprocessing)
- NumPy
- Pandas
- Matplotlib / Seaborn (for visualizations, if used)

---

## 📂 Project Structure
```
Dysgraphia-Detection/
│
├── app.py
├── model.py
├── preprocess.py
├── requirements.txt
├── README.md
│
├── model/
│   └── dysgraphia_resnet18.pth
│
├── assets/
│   └── screenshots/
│
└── data/
    └── sample_handwriting_images/
```

---

## ⚙️ How It Works
1. User uploads a handwriting sample (image).
2. The image is preprocessed (resizing, normalization, noise removal).
3. The preprocessed image is passed through a fine-tuned ResNet-18 model, which analyzes handwriting features (stroke patterns, spacing, pressure indicators, letter formation).
4. The model predicts the likelihood of dysgraphia-related indicators.
5. Results are displayed with a confidence score and simple explanation.

---

## 🚀 Installation

### Clone the repository
```bash
git clone https://github.com/Manoranjan005/Dysgraphia-Detection.git
```

### Navigate to the project folder
```bash
cd Dysgraphia-Detection
```

### Create a virtual environment
```bash
python -m venv .venv
```

### Activate the environment
**Windows**
```bash
.venv\Scripts\activate
```

**Linux/Mac**
```bash
source .venv/bin/activate
```

### Install dependencies
```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Application
```bash
streamlit run app.py
```

Open your browser and visit:
```
http://localhost:8501
```

---

## 🧠 Model Details
- **Model type:** ResNet-18 (transfer learning, fine-tuned on handwriting data)
- **Dataset:** Public dataset sourced from Kaggle *(add the exact dataset name/link here)*
- **Input:** Handwriting sample images
- **Output:** Dysgraphia risk classification (e.g., Likely / Unlikely) with confidence score
- **Accuracy:** *(add your model's test accuracy here)*

> **Note:** The dataset is not included in this repository (per standard practice for large data files). Instead, link the original Kaggle dataset page above so others can access the same source.

---

## 💬 Example Interaction

**Input:** Uploaded handwriting sample image

**Output:**
```
Prediction: Signs consistent with Dysgraphia detected
Confidence: 87%
Note: This is a screening result, not a medical diagnosis. Please consult a specialist for confirmation.
```

---

## 📌 Applications
- School-level early screening tool
- Special education support
- Parental awareness tool
- Assistive technology research
- Educational accessibility initiatives

---

## ⚠️ Disclaimer
This application is intended for **educational and screening purposes only**. It is not a substitute for professional medical or psychological diagnosis. Any concerns identified through this tool should be followed up with a qualified specialist.

---

## 🔮 Future Enhancements
- Larger and more diverse training dataset
- Multi-language handwriting support
- Mobile app version
- Integration with occupational therapy recommendations
- Explainable AI (highlighting specific handwriting features driving the prediction)
- Progress tracking over multiple samples

---

## 👨‍💻 Author
**Mano Ranjan KS**
Electronics and Communication Engineering
Machine Learning | Artificial Intelligence | Computer Vision

GitHub: https://github.com/Manoranjan005
LinkedIn: https://www.linkedin.com/in/mano-ranjan-a59aab338/

---

## 📜 License
This project is licensed under the MIT License.

---

## ⭐ Acknowledgements
- TensorFlow / Keras / PyTorch Community
- OpenCV
- Streamlit
- Python Open Source Community
