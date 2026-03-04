# Deepcatcher — Deepfake Detection

Detects deepfake images (Xception CNN) and videos (BiLSTM + Temporal Attention) via a Streamlit web app.

## Run the App

```bash
source venv/bin/activate
streamlit run app/main.py
```

## Train the Models

### Image Model (Xception)

1. Open `training/image/train_image_detector.ipynb` in VS Code
2. Make sure the **140k Real and Fake Faces** dataset is in `data/140k_real_fake/`
3. Run all cells
4. The trained `xception_model.h5` goes in `models/`

### Video Model (BiLSTM)

1. Open `training/video/train_video_detector.ipynb` in VS Code
2. Make sure the Celeb-DF dataset is available
3. Run all cells
4. The trained `lstm_deepfake_model.h5` goes in `models/`
