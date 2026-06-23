# 👁 EyeVision AI — AI Powered Eye Disease Detection

EyeVision AI is an intelligent deep learning web application that detects eye diseases from uploaded retinal/eye images using TensorFlow and Streamlit.

The system analyzes medical images and predicts possible eye conditions with confidence scores and an interactive dashboard.

---

## 🚀 Features

✅ Eye Disease Detection using Deep Learning
✅ Upload Eye Images (JPG / PNG / JPEG)
✅ Real-Time AI Prediction
✅ Confidence Score Visualization
✅ Prediction History Dashboard
✅ Modern Medical-Themed UI
✅ Streamlit Web Interface
✅ TensorFlow Model Integration

---

## 🩺 Supported Diseases

* Cataract
* Diabetic Retinopathy
* Glaucoma
* Normal Eye

---

## 🧠 Tech Stack

### Frontend

* Streamlit
* HTML
* CSS

### Backend

* Python

### AI / Deep Learning

* TensorFlow
* Keras
* NumPy

### Data Visualization

* Plotly
* Pandas

---

## 📂 Project Structure

```plaintext
EyeVisionAI/
│
├── app.py
├── model/
│    └── eye_model_final.h5
│
├── assets/
│
├── requirements.txt
│
└── README.md
```

---

## ⚙ Installation

Clone Repository

```bash
git clone YOUR_REPO_LINK
```

Move to project

```bash
cd EyeVisionAI
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run project

```bash
streamlit run app.py
```

---

## 📦 Requirements

```txt
streamlit
tensorflow
numpy
pillow
plotly
pandas
streamlit-option-menu
```

Generate automatically:

```bash
pip freeze > requirements.txt
```

---

## 🧪 Model Information

Input Size:

```plaintext
224 × 224
```

Model Type:

```plaintext
CNN / Transfer Learning
```

Output Classes:

```plaintext
Cataract
Diabetic Retinopathy
Glaucoma
Normal
```

---

## 📸 Screenshots

Add screenshots here:

```plaintext
assets/home.png
assets/predict.png
assets/result.png
```

Example:

```md
![Home](assets/home.png)

![Prediction](assets/predict.png)
```

---

## 📈 Future Improvements

* Grad-CAM Heatmap
* PDF Medical Report
* User Login System
* Cloud Deployment
* Doctor Recommendation System
* Explainable AI




