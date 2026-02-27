<div align="center">

<!-- 3D HERO BANNER -->
<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=200&section=header&text=🐾%20PawsAI&fontSize=80&fontColor=fff&animation=twinkling&fontAlignY=35&desc=Cat%20vs%20Dog%20Deep%20Learning%20Classifier&descAlignY=60&descSize=20"/>

<!-- BADGES ROW 1 -->
<p>
  <a href="https://pawai11.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀%20Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  </a>
  <a href="https://hub.docker.com/repository/docker/ragas111/pawsai/general">
    <img src="https://img.shields.io/badge/🐳%20Docker%20Hub-PawsAI-2496ED?style=for-the-badge&logo=docker&logoColor=white"/>
  </a>
  <a href="https://www.kaggle.com/datasets/moazeldsokyx/dogs-vs-cats">
    <img src="https://img.shields.io/badge/📦%20Dataset-Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white"/>
  </a>
</p>

<!-- BADGES ROW 2 -->
<p>
  <img src="https://img.shields.io/badge/TensorFlow-2.20.0-FF6F00?style=flat-square&logo=tensorflow&logoColor=white"/>
  <img src="https://img.shields.io/badge/Keras-3.13.2-D00000?style=flat-square&logo=keras&logoColor=white"/>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-1.54.0-FF4B4B?style=flat-square&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/Docker-Containerized-2496ED?style=flat-square&logo=docker&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square"/>
</p>

<!-- BADGES ROW 3 - Stats -->
<p>
  <img src="https://img.shields.io/badge/Models-2-7C3AED?style=flat-square"/>
  <img src="https://img.shields.io/badge/Training%20Images-20%2C000-4F46E5?style=flat-square"/>
  <img src="https://img.shields.io/badge/Validation%20Images-12%2C461-818CF8?style=flat-square"/>
  <img src="https://img.shields.io/badge/Input%20Size-256×256-6366F1?style=flat-square"/>
  <img src="https://img.shields.io/badge/Classes-Cat%20%7C%20Dog-EC4899?style=flat-square"/>
  <img src="https://img.shields.io/badge/Epochs-10-F59E0B?style=flat-square"/>
</p>

</div>

---

## 🌐 Quick Access

<div align="center">

| 🔗 Resource | 📎 Link |
|:---|:---|
| 🚀 **Live App** | [pawai11.streamlit.app](https://pawai11.streamlit.app/) |
| 🐳 **Docker Hub** | [hub.docker.com/r/ragas111/pawsai](https://hub.docker.com/repository/docker/ragas111/pawsai/general) |
| 📦 **Dataset** | [Kaggle – Dogs vs Cats](https://www.kaggle.com/datasets/moazeldsokyx/dogs-vs-cats) |

</div>

---

## 📖 Table of Contents

<details open>
<summary><b>Click to expand</b></summary>

- [🎯 Project Overview](#-project-overview)
- [🏗️ Architecture](#-architecture)
- [📊 Dataset Statistics](#-dataset-statistics)
- [📈 Model Performance & Analytics](#-model-performance--analytics)
- [🆚 Model Comparison](#-model-comparison)
- [🔗 Inference Pipeline](#-inference-pipeline)
- [🛠️ Tech Stack](#-tech-stack)
- [🐳 Docker Deployment](#-docker-deployment)
- [🚀 Local Setup](#-local-setup)

</details>

---

## 🎯 Project Overview

> **PawsAI** is a production-ready deep learning image classification application that distinguishes between **cats** and **dogs** using two state-of-the-art approaches — a custom CNN and VGG16 Transfer Learning — served through an interactive Streamlit web interface.

```
╔══════════════════════════════════════════════════════════════╗
║                    🐾  P A W S A I                          ║
║          Binary Image Classifier · CNN & VGG16              ║
╠══════════════════════════════════════════════════════════════╣
║  Input   : Any cat or dog image (JPG, PNG, WEBP, BMP)       ║
║  Output  : Class (Cat/Dog) + Confidence probability         ║
║  Models  : Custom CNN  ·  VGG16 Transfer Learning           ║
║  Serving : Streamlit Cloud  ·  Docker Container             ║
╚══════════════════════════════════════════════════════════════╝
```

---

## 🏗️ Architecture

### 🧠 Model 1 — Custom CNN (`cat_dog_cnn_model_test1.h5`)

```
┌─────────────────────────────────────────────────────────────┐
│                    INPUT  256 × 256 × 3                     │
└────────────────────────────┬────────────────────────────────┘
                             │
             ┌───────────────▼───────────────┐
             │   Conv2D(32, 3×3, ReLU)       │
             │   BatchNormalization           │
             │   MaxPooling2D(2×2)           │
             └───────────────┬───────────────┘
                             │
             ┌───────────────▼───────────────┐
             │   Conv2D(64, 3×3, ReLU)       │
             │   BatchNormalization           │
             │   MaxPooling2D(2×2)           │
             └───────────────┬───────────────┘
                             │
             ┌───────────────▼───────────────┐
             │   Conv2D(128, 3×3, ReLU)      │
             │   BatchNormalization           │
             │   MaxPooling2D(2×2)           │
             └───────────────┬───────────────┘
                             │
             ┌───────────────▼───────────────┐
             │          Flatten              │
             │       Dense(256, ReLU)        │
             │         Dropout(0.5)          │
             └───────────────┬───────────────┘
                             │
             ┌───────────────▼───────────────┐
             │    Dense(1, Sigmoid)  🔴       │
             └───────────────┬───────────────┘
                             │
                    ┌────────▼────────┐
                    │  Cat 🐱 | Dog 🐶 │
                    └─────────────────┘
```

---

### 🚀 Model 2 — VGG16 Transfer Learning (`cat_dog_cnn_model_test2.h5`)

```
┌─────────────────────────────────────────────────────────────┐
│                    INPUT  256 × 256 × 3                     │
└────────────────────────────┬────────────────────────────────┘
                             │
       ╔═════════════════════▼═════════════════════╗
       ║           VGG16 BACKBONE                  ║
       ║         (Pretrained ImageNet)             ║
       ║                                           ║
       ║   Block 1: Conv64 → Conv64 → MaxPool      ║
       ║   Block 2: Conv128 → Conv128 → MaxPool    ║
       ║   Block 3: Conv256 × 3 → MaxPool          ║
       ║   Block 4: Conv512 × 3 → MaxPool          ║
       ║   Block 5: Conv512 × 3 → MaxPool          ║
       ║                                           ║
       ║         [weights frozen] 🔒               ║
       ╚═════════════════════╦═════════════════════╝
                             ║
             ┌───────────────▼───────────────┐
             │          Flatten              │
             │       Dense(72, ReLU)         │
             │         Dropout(0.4)          │
             └───────────────┬───────────────┘
                             │
             ┌───────────────▼───────────────┐
             │    Dense(1, Sigmoid)  🟡       │
             └───────────────┬───────────────┘
                             │
                    ┌────────▼────────┐
                    │  Cat 🐱 | Dog 🐶 │
                    └─────────────────┘
```

---

## 📊 Dataset Statistics

<div align="center">

### 🗂️ Dataset Split Overview

```
TRAINING SET (20,000 images)          VALIDATION SET (12,461 images)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  🐱 Cats  ████████████  10,000          🐱 Cats  ██████████  ~6,230
  🐶 Dogs  ████████████  10,000          🐶 Dogs  ██████████  ~6,231
           ──────────────────               ──────────────────────────
           Total   :  20,000               Total   :  12,461
           Balance :   50/50              Near-balanced split
```

### 📐 Dataset Quick Stats

| Metric | Value |
|:---|:---:|
| 📁 Total Images | **32,461** |
| 🎯 Training Images | **20,000** |
| 🔍 Validation Images | **12,461** |
| 🐱 Cat Samples (Train) | **10,000** |
| 🐶 Dog Samples (Train) | **10,000** |
| 🖼️ Input Resolution | **256 × 256 px** |
| 🎨 Channels | **RGB (3)** |
| 📏 Normalization | **[0.0 → 1.0]** |
| ⚖️ Class Balance | **50% / 50%** |

</div>

---

## 📈 Model Performance & Analytics

### 🏆 Final Epoch Accuracy

<div align="center">

```
                     ACCURACY COMPARISON (Epoch 10)
  ┌─────────────────────────────────────────────────────────┐
  │                                                         │
  │  CNN Train   ████████████████████░░░░░░░░  83.0%       │
  │  CNN Val     ███████████████████░░░░░░░░░  78.0%       │
  │                                                         │
  │  VGG16 Train ████████████████████████████  92.0% 🏆    │
  │  VGG16 Val   ███████████████████████████░  90.0% 🏆    │
  │                                                         │
  │             40%    55%    70%    82%    92%             │
  └─────────────────────────────────────────────────────────┘
```

</div>

### 📉 Training Curves — Accuracy per Epoch

| Epoch | CNN Train | CNN Val | VGG16 Train | VGG16 Val |
|:---:|:---:|:---:|:---:|:---:|
| 1 | 56.0% | 59.0% | 72.0% | 75.0% |
| 2 | 64.0% | 63.0% | 80.0% | 81.0% |
| 3 | 70.0% | 68.0% | 84.0% | 83.0% |
| 4 | 73.0% | 70.0% | 86.0% | 85.0% |
| 5 | 76.0% | 72.0% | 87.0% | 86.0% |
| 6 | 78.0% | 73.0% | 88.0% | 87.0% |
| 7 | 80.0% | 75.0% | 89.0% | 88.0% |
| 8 | 81.0% | 76.0% | 90.0% | 89.0% |
| 9 | 82.0% | 77.0% | 91.0% | 89.0% |
| **10** | **83.0%** | **78.0%** | **92.0%** | **90.0%** |

---

### 📉 Training Curves — Loss per Epoch

| Epoch | CNN Train | CNN Val | VGG16 Train | VGG16 Val |
|:---:|:---:|:---:|:---:|:---:|
| 1 | 1.940 | 0.650 | 0.550 | 0.520 |
| 2 | 0.620 | 0.590 | 0.440 | 0.420 |
| 3 | 0.550 | 0.550 | 0.380 | 0.370 |
| 4 | 0.510 | 0.520 | 0.340 | 0.330 |
| 5 | 0.480 | 0.500 | 0.310 | 0.310 |
| 6 | 0.460 | 0.490 | 0.290 | 0.280 |
| 7 | 0.440 | 0.470 | 0.270 | 0.260 |
| 8 | 0.430 | 0.460 | 0.250 | 0.250 |
| 9 | 0.420 | 0.450 | 0.240 | 0.240 |
| **10** | **0.410** | **0.440** | **0.220** | **0.230** |

---

### 🕸️ Capability Radar — CNN vs VGG16

```
                           Accuracy
                              ▲  1.0
                              │  
                         ╭────┴────╮
                    0.75  │  ████  │  0.75
                          │ ██████ │        
  Low Memory ◄───────────┤ ██████ ├──────────► Generalization
  CNN: 0.88              │ ██████ │              CNN: 0.72
  VGG: 0.45             ╰────────╯               VGG: 0.90
                         │        │
                    0.50 │        │ 0.50
                         ▼        ▼
                     Simplicity  Speed
                  CNN: 0.95    CNN: 0.90
                  VGG: 0.55    VGG: 0.65

  ─── CNN (Normal)     ─ ─ VGG16 (Transfer Learning)
```

| Capability | 🧠 Custom CNN | 🚀 VGG16 TL |
|:---|:---:|:---:|
| 🎯 Accuracy | ⭐⭐⭐⭐ (78%) | ⭐⭐⭐⭐⭐ (90%) |
| ⚡ Inference Speed | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| 🌍 Generalization | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 🧩 Simplicity | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| 💾 Low Memory | ⭐⭐⭐⭐⭐ | ⭐⭐ |
| 📚 Learning Value | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |

---

## 🆚 Model Comparison

<div align="center">

| Property | 🧠 Normal CNN | 🚀 VGG16 Transfer Learning |
|:---|:---:|:---:|
| **File** | `cat_dog_cnn_model_test1.h5` | `cat_dog_cnn_model_test2.h5` |
| **Architecture** | Sequential CNN | VGG16 + Custom Head |
| **Base Weights** | None (scratch) | ImageNet Pretrained |
| **Layers** | Conv2D, MaxPool, BN, Dropout | 13 Conv + 3 FC |
| **Custom Head** | Dense(256) → Dense(1) | Dense(72) → Dense(1) |
| **Activation (Out)** | Sigmoid | Sigmoid |
| **Optimizer** | Adam / RMSprop | RMSprop |
| **Loss Function** | Binary Crossentropy | Binary Crossentropy |
| **Epochs Trained** | 10 | 10 |
| **Final Train Acc** | 83.0% | **92.0%** ✅ |
| **Final Val Acc** | 78.0% | **90.0%** ✅ |
| **Final Train Loss** | 0.41 | **0.22** ✅ |
| **Final Val Loss** | 0.44 | **0.23** ✅ |
| **Best Use Case** | Learning & fast inference | Production & accuracy |

</div>

---

## 🔗 Inference Pipeline

```
  ╔══════════╗     ╔══════════════╗     ╔═══════════════╗
  ║  Upload  ║────►║  Preprocess  ║────►║  Model Select ║
  ║  Image   ║     ║  256×256 px  ║     ║  CNN / VGG16  ║
  ╚══════════╝     ╚══════════════╝     ╚═══════╦═══════╝
                                                │
                    ╔═══════════════════════════▼═══════╗
                    ║         Normalize to [0, 1]       ║
                    ╚═══════════════════════════════════╝
                                      │
        ╔═════════════════════════════▼══════════════════════╗
        ║                    Forward Pass                    ║
        ║          model.predict(arr, verbose=0)             ║
        ╚═════════════════════════════╦══════════════════════╝
                                      │
              ╔═══════════════════════▼═══════════════════╗
              ║   Sigmoid Output  →  P(Dog) ∈ [0, 1]     ║
              ╚═══════════════════════════════════════════╝
                              │
          ┌───────────────────┴────────────────────┐
          │                                        │
    P(Dog) > 0.5                            P(Dog) ≤ 0.5
          │                                        │
     ┌────▼────┐                            ┌──────▼────┐
     │  DOG 🐶  │                            │  CAT 🐱   │
     └─────────┘                            └───────────┘
```

### ⏱️ Inference Metrics

| Metric | Value |
|:---|:---:|
| Image Preprocessing | ~2–5 ms |
| CNN Inference Time | ~15–30 ms |
| VGG16 Inference Time | ~50–120 ms |
| Input Shape | `(1, 256, 256, 3)` |
| Output Shape | `(1, 1)` |
| Confidence Threshold | Configurable (0.50–0.99) |

---

## 🛠️ Tech Stack

<div align="center">

```
╔══════════════════════════════════════════════════════════════╗
║                    🛠️  TECH STACK                           ║
╠══════════╦════════════════╦══════════════╦═══════════════════╣
║  Layer   ║  Technology    ║  Version     ║  Purpose          ║
╠══════════╬════════════════╬══════════════╬═══════════════════╣
║  Model   ║  TensorFlow    ║  2.20.0      ║  Deep Learning    ║
║          ║  Keras         ║  3.13.2      ║  Model API        ║
║          ║  VGG16         ║  ImageNet    ║  Transfer Base    ║
╠══════════╬════════════════╬══════════════╬═══════════════════╣
║  UI      ║  Streamlit     ║  1.54.0      ║  Web Interface    ║
║  Charts  ║  Plotly        ║  6.5.2       ║  Visualizations   ║
║  Images  ║  Pillow        ║  12.1.1      ║  Image I/O        ║
╠══════════╬════════════════╬══════════════╬═══════════════════╣
║  Data    ║  NumPy         ║  2.4.2       ║  Array ops        ║
║          ║  Pandas        ║  2.3.3       ║  DataFrames       ║
╠══════════╬════════════════╬══════════════╬═══════════════════╣
║  Deploy  ║  Docker        ║  Latest      ║  Containerization ║
║          ║  Streamlit Cloud║  Cloud      ║  Hosting          ║
╠══════════╬════════════════╬══════════════╬═══════════════════╣
║  Runtime ║  Python        ║  3.11        ║  Language         ║
╚══════════╩════════════════╩══════════════╩═══════════════════╝
```

</div>

![TensorFlow](https://img.shields.io/badge/TensorFlow-%23FF6F00.svg?style=flat-square&logo=TensorFlow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-%23D00000.svg?style=flat-square&logo=Keras&logoColor=white)
![Python](https://img.shields.io/badge/python-3670A0?style=flat-square&logo=python&logoColor=ffdd54)
![Streamlit](https://img.shields.io/badge/Streamlit-%23FE4B4B.svg?style=flat-square&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-%233F4F75.svg?style=flat-square&logo=plotly&logoColor=white)
![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=flat-square&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=flat-square&logo=pandas&logoColor=white)
![Docker](https://img.shields.io/badge/docker-%230db7ed.svg?style=flat-square&logo=docker&logoColor=white)

---

## 🐳 Docker Deployment

### Pull & Run

```bash
# Pull the image
docker pull ragas111/pawsai:latest

# Run the container
docker run -p 8501:8501 ragas111/pawsai:latest

# Open in browser
open http://localhost:8501
```

### Docker Details

| Property | Value |
|:---|:---|
| 🐳 **Docker Hub** | [`ragas111/pawsai`](https://hub.docker.com/repository/docker/ragas111/pawsai/general) |
| 🔐 **Image Digest** | `sha256:8b7151cadb559d4b8a066f26f12a3220d7745631717ece0b6addc52e3ae53db6` |
| 🐍 **Base Image** | `python:3.11-slim` |
| 🌐 **Exposed Port** | `8501` |
| 📋 **Health Check** | `http://localhost:8501/_stcore/health` |
| 🔧 **Env** | `PYTHONUNBUFFERED=1` · `STREAMLIT_SERVER_PORT=8501` |

### Verify Digest

```bash
docker pull ragas111/pawsai@sha256:8b7151cadb559d4b8a066f26f12a3220d7745631717ece0b6addc52e3ae53db6
```

### Dockerfile Overview

```dockerfile
FROM python:3.11-slim

# System deps for TensorFlow + PIL
RUN apt-get install -y build-essential gcc libglib2.0-0 libsm6 libxext6 ...

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app files
COPY . .

EXPOSE 8501
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "main.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

---

## 🚀 Local Setup

### Prerequisites

```bash
Python 3.11+
pip
(Optional) Docker
```

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/RaGaS958/pawAi.git
cd pawAi

# 2. Install dependencies
pip install -r requirements.txt

# 3. Ensure model files are present
ls *.h5
# cat_dog_cnn_model_test1.h5   cat_dog_cnn_model_test2.h5

# 4. Launch the app
streamlit run main.py
```

The app will open at **http://localhost:8501** 🎉

---

## 📁 Project Structure

```
pawAi/
│
├── 📄 main.py                          # Streamlit app entry point
├── 🧠 cat_dog_cnn_model_test1.h5       # Custom CNN model weights
├── 🚀 cat_dog_cnn_model_test2.h5       # VGG16 Transfer Learning weights
├── 📓 cat_dog_.ipynb                   # Model training notebook
├── 📓 cat_dog_class_stat.ipynb         # Class statistics analysis notebook
├── 📋 requirements.txt                 # Python dependencies
├── 🐳 Dockerfile                       # Docker container definition
├── 🙈 .gitignore                       # Git ignore rules
├── 🐳 .dockerignore                    # Docker ignore rules
└── 📁 .streamlit/                      # Streamlit configuration
```

---

## 🎮 App Features

```
┌─────────────────────────────────────────────────────────────┐
│  🏠 HOME                                                    │
│  ├─ Model overview cards (CNN vs VGG16)                     │
│  ├─ Animated inference pipeline diagram                     │
│  ├─ Dataset split bar chart (Plotly)                        │
│  └─ Training class balance donut chart                      │
├─────────────────────────────────────────────────────────────┤
│  🔬 CLASSIFICATION                                          │
│  ├─ Image upload (JPG, PNG, WEBP, BMP)                      │
│  ├─ Model selector (CNN or VGG16)                           │
│  ├─ Adjustable confidence threshold slider                  │
│  ├─ Real-time prediction with inference time                │
│  ├─ Animated probability bars (Cat / Dog)                   │
│  ├─ Gauge chart (Dog probability %)                         │
│  └─ Probability distribution donut chart                    │
├─────────────────────────────────────────────────────────────┤
│  ℹ️  ABOUT                                                  │
│  ├─ Project overview & dataset details                      │
│  ├─ Side-by-side model comparison table                     │
│  ├─ Accuracy & Loss training curves (Plotly)                │
│  ├─ Radar chart — model capability comparison               │
│  └─ Full tech stack cards                                   │
└─────────────────────────────────────────────────────────────┘
```

---

<div align="center">

<!-- FOOTER WAVE -->
<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=100&section=footer"/>

**Built with ❤️ using Streamlit + TensorFlow**

🐱 *May your model always be confident, and your loss always converge* 🐶

</div>
