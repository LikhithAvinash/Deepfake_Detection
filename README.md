# Deepcatcher Deepfake Detection

An AI solution made to detect fake images and videos generated with artificial intelligence using deep learning.

---

## Overview

**Deepcatcher** is a web‑based application that analyses images and videos to determine if they are genuine or manipulated with deep‑learning techniques.  
It consists of a Streamlit frontend, a Django REST backend, and a set of TensorFlow/Keras models trained on real and synthetic datasets.  
Users can register, log in, upload media for prediction, save results, and submit feedback or reports.

---

## Features

- Binary classification of images (real/fake) with fine‑tuned MobileNetV2/Xception models.
- Video analysis using a frame‑wise Xception extractor and an LSTM for temporal modelling.
- Facial detection & cropping via MTCNN; data augmentation during training.
- User authentication, prediction history, and reporting system.
- Responsive Streamlit interface with multiple pages.
- GPU‑aware deployment with XLA flags.

---

## Repository structure

```
.
├── app                      # Streamlit frontend
│   ├── main.py
│   ├── pages
│   │   ├── authenticate.py
│   │   ├── information.py
│   │   ├── predict.py
│   │   ├── report.py
│   │   ├── media/
│   │   └── utils/
├── detection_model          # Model training assets & notebooks
│   └── training
├── data                     # Datasets (real/fake images, video samples)
├── models                   # Trained model files (.h5, .keras)
├── training                 # Additional training resources
├── requirements.txt         # Python dependencies
└── run.md                   # Example run commands
```

---

## Installation

1. **Clone the repository**

   ```bash
   git clone <your-repo-url>
   cd Deepcatcher_Detection
   ```

2. **Create & activate a virtual environment**

   ```bash
   python3 -m venv venv
   source venv/bin/activate       # Linux / macOS
   # .\venv\Scripts\activate     # Windows PowerShell
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **(Optional) Train or fine‑tune models**

   The notebooks under `detection_model/training` contain code for preprocessing and training models.  
   After training, place the resulting files in `models/` (e.g. `xception_finetuned.keras`) or update paths in the frontend/backend as needed.

---

## Running the application

From the project root with the virtual environment activated, run:

```bash
cd ~/Deepcatcher_Detection
source venv/bin/activate
XLA_FLAGS=--xla_gpu_cuda_data_dir=/usr/lib/nvidia-cuda-toolkit streamlit run app/main.py
```

- The `XLA_FLAGS` environment variable ensures GPU kernels are compiled when CUDA is installed.
- The Streamlit app will open in your default browser; use the sidebar to navigate between pages.

**Note:** If you are not using a GPU, you can omit the `XLA_FLAGS` prefix.

---

## Usage

1. **Authenticate**
   - Register a new account or sign in.
   - Authentication tokens are stored in session state.

2. **Predict**
   - Upload an image (PNG/JPG) or video (MP4/AVI/MOV/MKV/WebM).
   - For images, the model returns a probability and label.
   - For videos, frames are extracted, faces detected, and the LSTM outputs a fake/real score.
   - Authenticated users can save up to 10 image predictions.

3. **History & Reports**
   - View or delete saved predictions.
   - Submit a report if a prediction seems incorrect; the backend stores the feedback for review.

4. **Information**
   - Read about the model, usage tips, and credits.

---

## Configuration

- **Model files**  
  Place the trained models in `models/`:
  - `xception_finetuned.keras` – image classifier
  - `detection_model/training/xception_model.h5` and `video_folder/lstm_deepfake_model.h5` – video pipeline

- **Backend**
  - Django settings (database, allowed hosts, etc.) are in `backend/` if present.
  - Run migrations and start the server separately if you need to modify the API.

---

## Credits

- **Developer**: [Nicolas Mayoral](https://github.com/NKAmazing) – Universidad de Mendoza student.
- **Specialist Tutor**: Mariela Asensio.
- **Institution**: Universidad de Mendoza – Facultad de Ingeniería.

---

## License

_(Insert license information here, e.g., MIT, GPL, etc.)_

---

Enjoy using **Deepcatcher**! Feel free to contribute, open issues, or submit pull requests for improvements.
