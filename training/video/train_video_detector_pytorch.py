"""
Deepcatcher — Video Deepfake Detection (BiLSTM + Temporal Attention)
====================================================================
Pure PyTorch implementation. No TensorFlow dependency.

Architecture: Xception (feature extractor, timm) → Bidirectional LSTM
              with Temporal Attention → Binary classification

Dataset:  Celeb-DF (real + synthesized celebrity videos)
Pipeline: Extract faces (facenet-pytorch MTCNN) → Extract features (Xception/timm) →
          Sequence model (BiLSTM) → Binary classification

Training: Single-phase with EarlyStopping, ReduceLROnPlateau, label smoothing
Optimizations: Masking for variable-length sequences, class weights,
               dual output (Attention + Last State)

Output: lstm_deepfake_model.pt — combined with Xception CNN for video-level predictions

Requirements:
    pip install torch torchvision timm facenet-pytorch opencv-python
    pip install scikit-learn matplotlib seaborn numpy

Usage:
    python train_video_detector_pytorch.py
"""

# ============================================================
# Cell 1: Setup and Imports
# ============================================================
import os
import sys
import platform
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend (works on headless servers + Windows)
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import json
import random
import copy
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight as sk_class_weight
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc as sk_auc, accuracy_score
)

# timm — provides pretrained Xception in PyTorch
try:
    import timm
except ImportError:
    raise ImportError(
        "timm is required for Xception in PyTorch. Install with:\n"
        "  pip install timm"
    )

# facenet-pytorch — pure PyTorch MTCNN (no TensorFlow dependency)
try:
    from facenet_pytorch import MTCNN as FaceNetMTCNN
except ImportError:
    raise ImportError(
        "facenet-pytorch is required for PyTorch MTCNN. Install with:\n"
        "  pip install facenet-pytorch"
    )

# ============================================================
# Reproducibility
# ============================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ============================================================
# Device
# ============================================================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"PyTorch version: {torch.__version__}")
print(f"Platform: {platform.system()} {platform.machine()}")
print(f"Device: {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")

# Windows requires num_workers=0 for DataLoader (no fork support)
NUM_WORKERS = 0 if platform.system() == 'Windows' else 2

# ============================================================
# Cell 2: Configuration and Hyperparameters
# ============================================================
# Video directories (Celeb-DF dataset)
# >>> CHANGE THESE FOR YOUR ENVIRONMENT <<<
REAL_VIDEO_DIR = r'/media/user/6877-8AA0/celeb-df/Celeb-real'
FAKE_VIDEO_DIR = r'/media/user/6877-8AA0/celeb-df/Celeb-synthesis'

# Where to cache extracted features (avoids re-extracting on every run)
SAVE_FEATURES_DIR = os.path.join('training', 'video', 'processed_features_pt')

# Training Parameters
MAX_SEQ_LENGTH = 30       # Frames per video (30 captures good temporal info)
NUM_VIDEOS_TO_USE = None  # None = ALL videos; set to int for quick testing
EPOCHS = 50               # Max epochs (EarlyStopping will cut short)
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
IMAGE_SIZE = (224, 224)   # Face crop size for Xception input
FEATURE_DIM = None        # Auto-detected from Xception output
LABEL_SMOOTHING = 0.05

# Output Paths
LSTM_SAVE_PATH = os.path.join('models', 'lstm_deepfake_model.pt')
HISTORY_SAVE_PATH = os.path.join('training', 'video', 'training_history_pt.json')

# Create directories
os.makedirs(SAVE_FEATURES_DIR, exist_ok=True)
os.makedirs('models', exist_ok=True)

print("=" * 60)
print("DEEPFAKE VIDEO DETECTION — LSTM TRAINING (PyTorch)")
print("=" * 60)
print(f"Timestamp:     {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Real videos:   {REAL_VIDEO_DIR}")
print(f"Fake videos:   {FAKE_VIDEO_DIR}")
print(f"Features dir:  {SAVE_FEATURES_DIR}")
print(f"Seq length:    {MAX_SEQ_LENGTH} frames")
print(f"Batch size:    {BATCH_SIZE}")
print(f"Max epochs:    {EPOCHS}")
print(f"Learning rate: {LEARNING_RATE}")
print(f"Num workers:   {NUM_WORKERS}")


# ============================================================
# Cell 3: Load MTCNN Face Detector and Xception Feature Extractor
# ============================================================
print("\n[1/2] Loading MTCNN Face Detector (PyTorch)...")
detector = FaceNetMTCNN(
    keep_all=False,          # Return only the most confident face
    device=DEVICE,
    select_largest=True,     # If multiple faces, pick largest
    min_face_size=40,
    thresholds=[0.6, 0.7, 0.7],
)
print("  -> MTCNN loaded (facenet-pytorch, pure PyTorch)")

print("\n[2/2] Loading Xception feature extractor (timm)...")

# timm's Xception as feature extractor (num_classes=0 removes classification head)
# This outputs a 2048-dim feature vector per image.
feature_extractor = timm.create_model('xception', pretrained=True, num_classes=0)
feature_extractor.eval()
feature_extractor = feature_extractor.to(DEVICE)

# Auto-detect feature dimension
with torch.no_grad():
    dummy = torch.zeros(1, 3, IMAGE_SIZE[0], IMAGE_SIZE[1]).to(DEVICE)
    FEATURE_DIM = feature_extractor(dummy).shape[-1]

print(f"  -> Xception feature extractor: {FEATURE_DIM}-dim features per frame")
print(f"  -> Feature extractor ready!")

# ImageNet normalization constants (used by Xception/timm)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_for_xception(faces_np):
    """
    Preprocess face images for Xception (timm).
    Input:  (N, H, W, 3) numpy uint8 or float [0,255]
    Output: torch tensor (N, 3, H, W) normalized to ImageNet stats
    """
    imgs = faces_np.astype(np.float32) / 255.0
    imgs = (imgs - IMAGENET_MEAN) / IMAGENET_STD
    imgs = np.transpose(imgs, (0, 3, 1, 2))  # HWC -> CHW
    return torch.from_numpy(imgs).float()


# CNN classifier for combined scoring (Xception + binary head)
class XceptionClassifier(nn.Module):
    """Xception with a binary classification head for CNN scoring."""
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model('xception', pretrained=True, num_classes=0)
        self.head = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        features = self.backbone(x)
        return self.head(features)


# Try loading fine-tuned .pt weights if available
xception_pt_path = os.path.join('models', 'xception_model.pt')
cnn_classifier = XceptionClassifier().to(DEVICE)
cnn_classifier.eval()
if os.path.exists(xception_pt_path):
    cnn_classifier.load_state_dict(torch.load(xception_pt_path, map_location=DEVICE))
    print(f"  -> Loaded fine-tuned CNN classifier from {xception_pt_path}")
else:
    print(f"  -> No fine-tuned .pt found at {xception_pt_path}")
    print(f"     CNN scoring will use pretrained ImageNet weights (not deepfake-tuned)")


# ============================================================
# Cell 4: Face Extraction from Video
# ============================================================
def get_faces_from_video(video_path, max_frames=MAX_SEQ_LENGTH):
    """
    Extract evenly-spaced face crops from a video using facenet-pytorch MTCNN.
    Returns: numpy array of face images, shape (N, 224, 224, 3) RGB, N <= max_frames
    """
    faces = []
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return np.array([])

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return np.array([])

    # Sample 2x more frames than needed (handles detection failures)
    sample_count = min(total_frames, max_frames * 2)
    step = max(1, total_frames // sample_count)
    frame_indices = list(range(0, total_frames, step))[:sample_count]

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue

        # Convert BGR -> RGB for MTCNN
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect faces with facenet-pytorch MTCNN
        # Returns boxes (N, 4) as [x1, y1, x2, y2] and probs (N,)
        boxes, probs = detector.detect(frame_rgb)
        if boxes is None or len(boxes) == 0:
            continue

        # Pick the face with highest confidence
        best_idx = int(np.argmax(probs))
        conf = probs[best_idx]

        # Skip low-confidence detections (false positives)
        if conf < 0.9:
            continue

        x1_raw, y1_raw, x2_raw, y2_raw = boxes[best_idx]
        w = x2_raw - x1_raw
        h = y2_raw - y1_raw

        # Add 10% margin around face for context
        margin_w = int(w * 0.1)
        margin_h = int(h * 0.1)
        x1 = max(0, int(x1_raw) - margin_w)
        y1 = max(0, int(y1_raw) - margin_h)
        x2 = min(frame.shape[1], int(x2_raw) + margin_w)
        y2 = min(frame.shape[0], int(y2_raw) + margin_h)

        face = frame_rgb[y1:y2, x1:x2]
        if face.size == 0:
            continue

        face = cv2.resize(face, IMAGE_SIZE)
        faces.append(face)

        if len(faces) >= max_frames:
            break

    cap.release()
    return np.array(faces) if faces else np.array([])


print("[INFO] get_faces_from_video() defined")


# ============================================================
# Cell 5: Feature Extraction and Caching
# ============================================================
@torch.no_grad()
def extract_features_batch(faces_np, batch_size=16):
    """Extract Xception features from a numpy array of face images."""
    all_features = []
    for i in range(0, len(faces_np), batch_size):
        batch = faces_np[i:i + batch_size]
        tensor = preprocess_for_xception(batch).to(DEVICE)
        feats = feature_extractor(tensor).cpu().numpy()
        all_features.append(feats)
    return np.concatenate(all_features, axis=0)


def process_and_save_features(video_paths, label, save_prefix):
    """
    Extract Xception features from videos and save as .npy files.
    Skips videos that are already processed (cached).
    """
    count = 0
    skipped = 0
    failed = 0
    total = len(video_paths)

    for i, video_path in enumerate(video_paths):
        filename = os.path.basename(video_path).split('.')[0]
        save_path = os.path.join(SAVE_FEATURES_DIR, f"{save_prefix}_{filename}.npy")

        # Skip if already processed (cache hit)
        if os.path.exists(save_path):
            count += 1
            skipped += 1
            continue

        try:
            # 1. Extract face crops from video
            faces = get_faces_from_video(video_path)

            if len(faces) < 5:  # Need at least 5 good frames
                failed += 1
                continue

            # 2. Extract features using Xception
            features = extract_features_batch(faces)

            # 3. Save features + metadata as .npy
            data = {
                'features': features,
                'label': label,
                'num_frames': len(features),
                'video_name': filename
            }
            np.save(save_path, data)
            count += 1

        except Exception as e:
            failed += 1
            print(f"\n  [WARN] Failed: {filename} -- {e}")

        # Progress report every 10 videos
        if (i + 1) % 10 == 0 or (i + 1) == total:
            print(f"  {save_prefix}: {i+1}/{total} "
                  f"({count} saved, {skipped} cached, {failed} failed)")

    print(f"  [DONE] {save_prefix}: {count} total features saved\n")


print("[INFO] process_and_save_features() defined")


# ============================================================
# Cell 6: Load Features with Padding and Masking
# ============================================================
def load_features(features_dir, max_seq_length):
    """
    Load saved .npy feature files and prepare for LSTM training.
    Returns:
        X: (N_videos, max_seq_length, FEATURE_DIM) float32
        y: (N_videos,) float32 labels (0=real, 1=fake)
        lengths: (N_videos,) int64 actual sequence lengths
        video_names: list of video filenames
    """
    X = []
    y = []
    lengths = []
    video_names = []

    feature_files = sorted(glob.glob(os.path.join(features_dir, "*.npy")))

    if not feature_files:
        raise FileNotFoundError(f"No .npy files found in {features_dir}")

    for file in feature_files:
        try:
            data = np.load(file, allow_pickle=True).item()
            features = data['features']
            label = data['label']
            name = data.get('video_name', os.path.basename(file))

            # Reject sequences that are too short
            if len(features) < 5:
                continue

            actual_len = min(len(features), max_seq_length)

            # Pad or truncate to fixed length
            if len(features) < max_seq_length:
                # Zero-pad at the end (masking ignores these)
                pad_width = max_seq_length - len(features)
                features = np.pad(features, ((0, pad_width), (0, 0)), mode='constant')
            else:
                # Evenly sample frames (preserves temporal distribution)
                indices = np.linspace(0, len(features) - 1, max_seq_length, dtype=int)
                features = features[indices]
                actual_len = max_seq_length

            X.append(features)
            y.append(label)
            lengths.append(actual_len)
            video_names.append(name)

        except Exception as e:
            print(f"  [WARN] Could not load {file}: {e}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    lengths = np.array(lengths, dtype=np.int64)

    n_real = np.sum(y == 0)
    n_fake = np.sum(y == 1)
    print(f"  Total samples: {len(X)}")
    print(f"  Real: {int(n_real)} | Fake: {int(n_fake)} | Ratio: {n_fake/(n_real+1e-8):.2f}")
    print(f"  Feature shape: {X.shape}")

    return X, y, lengths, video_names


print("[INFO] load_features() defined")


# ============================================================
# Cell 7: Temporal Attention Layer (PyTorch)
# ============================================================
class TemporalAttention(nn.Module):
    """
    Learns which video frames are most important for real/fake decision.

    Input:  (batch, timesteps, features) -- all LSTM hidden states
    Output: (batch, features) -- weighted combination of all timesteps
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, inputs, mask=None):
        # inputs: (batch, T, features)
        score = torch.tanh(self.W(inputs))           # (batch, T, features)
        attention_scores = self.v(score).squeeze(-1)  # (batch, T)

        # Apply mask: set padded positions to -inf before softmax
        if mask is not None:
            attention_scores = attention_scores.masked_fill(~mask, float('-inf'))

        attention_weights = F.softmax(attention_scores, dim=1)  # (batch, T)
        # Weighted sum of all timesteps
        context = torch.sum(inputs * attention_weights.unsqueeze(-1), dim=1)  # (batch, F)
        return context


# ============================================================
# Cell 8: BiLSTM Model with Dual Output (PyTorch)
# ============================================================
class DeepfakeVideoDetector(nn.Module):
    """
    BiLSTM with Temporal Attention + Last State dual output.

    Architecture:
        Input (batch, 30, 2048)
          -> LayerNorm
          -> BiLSTM(128) -> Dropout(0.4)
          -> BiLSTM(64)  -> Dropout(0.3)
          -> [Attention output] + [Last state] -> Concatenate (256)
          -> Dense(128) -> BN -> Dropout(0.4)
          -> Dense(64)  -> BN -> Dropout(0.3)
          -> Dense(1)   -> Sigmoid
    """
    def __init__(self, feature_dim, hidden1=128, hidden2=64):
        super().__init__()

        self.layer_norm = nn.LayerNorm(feature_dim)

        # BiLSTM layer 1
        self.lstm1 = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden1,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )
        self.dropout1 = nn.Dropout(0.4)

        # BiLSTM layer 2
        self.lstm2 = nn.LSTM(
            input_size=hidden1 * 2,  # bidirectional doubles output
            hidden_size=hidden2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )
        self.dropout2 = nn.Dropout(0.3)

        lstm2_out_dim = hidden2 * 2  # bidirectional

        # Temporal Attention
        self.attention = TemporalAttention(lstm2_out_dim)

        # Classification head (dual output: attention + last_state)
        combined_dim = lstm2_out_dim * 2

        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.4),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x, lengths=None):
        """
        Args:
            x: (batch, seq_len, feature_dim)
            lengths: (batch,) actual sequence lengths (for masking)
        """
        batch_size, seq_len, _ = x.shape

        # Create mask (True = valid, False = padded)
        if lengths is not None:
            mask = torch.arange(seq_len, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
        else:
            mask = (x.abs().sum(dim=-1) > 0)

        # LayerNorm
        x = self.layer_norm(x)

        # Pack padded sequences for efficient LSTM
        if lengths is not None:
            lengths_clamped = lengths.clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths_clamped, batch_first=True, enforce_sorted=False
            )
            out1, _ = self.lstm1(packed)
            out1, _ = nn.utils.rnn.pad_packed_sequence(out1, batch_first=True, total_length=seq_len)
        else:
            out1, _ = self.lstm1(x)

        out1 = self.dropout1(out1)

        if lengths is not None:
            packed2 = nn.utils.rnn.pack_padded_sequence(
                out1, lengths_clamped, batch_first=True, enforce_sorted=False
            )
            out2, _ = self.lstm2(packed2)
            out2, _ = nn.utils.rnn.pad_packed_sequence(out2, batch_first=True, total_length=seq_len)
        else:
            out2, _ = self.lstm2(out1)

        out2 = self.dropout2(out2)

        # Dual output
        attention_output = self.attention(out2, mask=mask)
        last_state = out2[:, -1, :]

        combined = torch.cat([attention_output, last_state], dim=-1)
        output = self.classifier(combined)
        return output.squeeze(-1)


# ============================================================
# Cell 9: PyTorch Dataset
# ============================================================
class VideoFeatureDataset(Dataset):
    """PyTorch Dataset for video feature sequences."""
    def __init__(self, X, y, lengths):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()
        self.lengths = torch.from_numpy(lengths).long()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.lengths[idx]


# ============================================================
# Cell 10: Training Utilities
# ============================================================
def compute_auc(y_true, y_pred_proba):
    """Compute AUC score safely."""
    try:
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        return sk_auc(fpr, tpr)
    except Exception:
        return 0.0


def train_one_epoch(model, dataloader, optimizer, criterion, class_weights_tensor, device):
    """Train for one epoch. Returns (avg_loss, accuracy, auc)."""
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    for X_batch, y_batch, len_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        len_batch = len_batch.to(device)

        optimizer.zero_grad()
        outputs = model(X_batch, len_batch)

        # Per-sample weights based on class
        if class_weights_tensor is not None:
            sample_weights = torch.where(
                y_batch >= 0.5,
                class_weights_tensor[1],
                class_weights_tensor[0]
            )
            loss = criterion(outputs, y_batch)
            loss = (loss * sample_weights).mean()
        else:
            loss = criterion(outputs, y_batch).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * X_batch.size(0)
        all_preds.extend(outputs.detach().cpu().numpy().tolist())
        all_labels.extend(y_batch.cpu().numpy().tolist())

    avg_loss = total_loss / len(dataloader.dataset)
    # For AUC/accuracy, round smoothed labels back to 0/1
    labels_hard = [1 if l >= 0.5 else 0 for l in all_labels]
    preds_binary = [1 if p >= 0.5 else 0 for p in all_preds]
    acc = accuracy_score(labels_hard, preds_binary)
    auc_val = compute_auc(labels_hard, all_preds)
    return avg_loss, acc, auc_val


@torch.no_grad()
def evaluate(model, dataloader, criterion, class_weights_tensor, device):
    """Evaluate model. Returns (avg_loss, accuracy, auc, all_preds, all_labels)."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    for X_batch, y_batch, len_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        len_batch = len_batch.to(device)

        outputs = model(X_batch, len_batch)

        if class_weights_tensor is not None:
            sample_weights = torch.where(
                y_batch >= 0.5,
                class_weights_tensor[1],
                class_weights_tensor[0]
            )
            loss = criterion(outputs, y_batch)
            loss = (loss * sample_weights).mean()
        else:
            loss = criterion(outputs, y_batch).mean()

        total_loss += loss.item() * X_batch.size(0)
        all_preds.extend(outputs.cpu().numpy().tolist())
        all_labels.extend(y_batch.cpu().numpy().tolist())

    avg_loss = total_loss / len(dataloader.dataset)
    labels_hard = [1 if l >= 0.5 else 0 for l in all_labels]
    preds_binary = [1 if p >= 0.5 else 0 for p in all_preds]
    acc = accuracy_score(labels_hard, preds_binary)
    auc_val = compute_auc(labels_hard, all_preds)
    return avg_loss, acc, auc_val, all_preds, all_labels


def train_model(model, train_loader, val_loader, epochs, lr, class_weights_tensor,
                device, save_path, patience=10, lr_patience=5, lr_factor=0.3):
    """
    Full training loop with:
    - EarlyStopping (monitors val_auc, patience=10)
    - ReduceLROnPlateau (monitors val_loss, patience=5, factor=0.3)
    - ModelCheckpoint (saves best by val_auc)
    - Label smoothing applied via smoothed targets

    Returns: history dict
    """
    optimizer = Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', patience=lr_patience,
        factor=lr_factor, min_lr=1e-6, verbose=True
    )
    criterion = nn.BCELoss(reduction='none')

    history = {
        'loss': [], 'accuracy': [], 'auc': [],
        'val_loss': [], 'val_accuracy': [], 'val_auc': []
    }

    best_val_auc = 0.0
    best_model_state = None
    epochs_no_improve = 0

    print(f"\nStarting training... (max {epochs} epochs, patience={patience})\n")

    for epoch in range(1, epochs + 1):
        train_loss, train_acc, train_auc = train_one_epoch(
            model, train_loader, optimizer, criterion, class_weights_tensor, device
        )
        val_loss, val_acc, val_auc, _, _ = evaluate(
            model, val_loader, criterion, class_weights_tensor, device
        )

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        history['loss'].append(train_loss)
        history['accuracy'].append(train_acc)
        history['auc'].append(train_auc)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_acc)
        history['val_auc'].append(val_auc)

        print(f"Epoch {epoch:3d}/{epochs} | "
              f"Loss: {train_loss:.4f} Acc: {train_acc:.4f} AUC: {train_auc:.4f} | "
              f"Val Loss: {val_loss:.4f} Val Acc: {val_acc:.4f} Val AUC: {val_auc:.4f} | "
              f"LR: {current_lr:.2e}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_model_state = copy.deepcopy(model.state_dict())
            torch.save(best_model_state, save_path)
            print(f"  -> Saved best model (val_auc={val_auc:.4f})")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"\n  Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\n  Restored best model weights (val_auc={best_val_auc:.4f})")

    return history


# ============================================================
# Combined CNN + LSTM testing helper
# ============================================================
LSTM_WEIGHT = 0.6
CNN_WEIGHT = 0.4


@torch.no_grad()
def process_video_combined(video_path, lstm_model):
    """
    Process a single video through the full CNN+LSTM pipeline.
    Returns: (lstm_score, cnn_score, combined_score) or None if failed.
    """
    faces = get_faces_from_video(video_path)
    if len(faces) < 5:
        return None

    faces_tensor = preprocess_for_xception(faces).to(DEVICE)

    # CNN Score (average per-frame predictions)
    try:
        cnn_preds = cnn_classifier(faces_tensor).cpu().numpy().flatten()
        cnn_score = float(np.mean(cnn_preds))
    except Exception:
        cnn_score = 0.5

    # Extract features for LSTM
    features = feature_extractor(faces_tensor).cpu().numpy()

    actual_len = min(len(features), MAX_SEQ_LENGTH)
    if features.shape[0] < MAX_SEQ_LENGTH:
        pad = MAX_SEQ_LENGTH - features.shape[0]
        features = np.pad(features, ((0, pad), (0, 0)), mode='constant')
    else:
        features = features[:MAX_SEQ_LENGTH]

    lstm_in = torch.from_numpy(features).float().unsqueeze(0).to(DEVICE)
    len_in = torch.tensor([actual_len], dtype=torch.long).to(DEVICE)
    lstm_model.eval()
    lstm_score = float(lstm_model(lstm_in, len_in).cpu().numpy())

    combined_score = (LSTM_WEIGHT * lstm_score) + (CNN_WEIGHT * cnn_score)
    return lstm_score, cnn_score, combined_score


# ============================================================
# MAIN EXECUTION
# ============================================================
def main():
    """Main training pipeline — wrapped in function for Windows compatibility."""
    global FEATURE_DIM

    # ==== STEP 1: Extract Features ====
    print("\n" + "=" * 60)
    print("STEP 1: EXTRACTING FEATURES FROM VIDEOS")
    print("=" * 60)

    real_videos = sorted(glob.glob(os.path.join(REAL_VIDEO_DIR, "*.mp4")))
    fake_videos = sorted(glob.glob(os.path.join(FAKE_VIDEO_DIR, "*.mp4")))

    if NUM_VIDEOS_TO_USE is not None:
        real_videos = real_videos[:NUM_VIDEOS_TO_USE]
        fake_videos = fake_videos[:NUM_VIDEOS_TO_USE]

    print(f"Real videos found: {len(real_videos)}")
    print(f"Fake videos found: {len(fake_videos)}")

    if len(real_videos) == 0 or len(fake_videos) == 0:
        raise FileNotFoundError(
            "No videos found! Check REAL_VIDEO_DIR and FAKE_VIDEO_DIR paths."
        )

    print("\nProcessing REAL videos (label=0)...")
    process_and_save_features(real_videos, 0, "real")

    print("Processing FAKE videos (label=1)...")
    process_and_save_features(fake_videos, 1, "fake")

    print("Feature extraction complete!")

    # ==== STEP 2: Load Features and Split ====
    print("\n" + "=" * 60)
    print("STEP 2: LOADING FEATURES AND SPLITTING DATA")
    print("=" * 60)

    X, y, seq_lengths, video_names = load_features(SAVE_FEATURES_DIR, MAX_SEQ_LENGTH)

    X_train, X_temp, y_train, y_temp, len_train, len_temp = train_test_split(
        X, y, seq_lengths, test_size=0.3, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test, len_val, len_test = train_test_split(
        X_temp, y_temp, len_temp, test_size=0.5, random_state=SEED, stratify=y_temp
    )

    print(f"\n  Train: {len(X_train)} ({int(np.sum(y_train==0))} real, {int(np.sum(y_train==1))} fake)")
    print(f"  Val:   {len(X_val)} ({int(np.sum(y_val==0))} real, {int(np.sum(y_val==1))} fake)")
    print(f"  Test:  {len(X_test)} ({int(np.sum(y_test==0))} real, {int(np.sum(y_test==1))} fake)")

    weights = sk_class_weight.compute_class_weight(
        'balanced', classes=np.unique(y_train), y=y_train
    )
    class_weights_dict = {i: w for i, w in enumerate(weights)}
    class_weights_tensor = torch.tensor([weights[0], weights[1]], dtype=torch.float32).to(DEVICE)
    print(f"\n  Class weights: {class_weights_dict}")

    # Label smoothing
    y_train_smooth = np.clip(y_train, LABEL_SMOOTHING, 1.0 - LABEL_SMOOTHING)
    y_val_smooth = np.clip(y_val, LABEL_SMOOTHING, 1.0 - LABEL_SMOOTHING)

    train_dataset = VideoFeatureDataset(X_train, y_train_smooth, len_train)
    val_dataset = VideoFeatureDataset(X_val, y_val_smooth, len_val)
    test_dataset = VideoFeatureDataset(X_test, y_test, len_test)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available()
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available()
    )

    # ==== STEP 3: Build & Train LSTM ====
    print("\n" + "=" * 60)
    print("STEP 3: BUILDING & TRAINING LSTM MODEL")
    print("=" * 60)

    model = DeepfakeVideoDetector(FEATURE_DIM).to(DEVICE)
    print(f"\nModel architecture:")
    print(model)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Total params: {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")

    history = train_model(
        model, train_loader, val_loader,
        epochs=EPOCHS, lr=LEARNING_RATE,
        class_weights_tensor=class_weights_tensor,
        device=DEVICE, save_path=LSTM_SAVE_PATH,
        patience=10, lr_patience=5, lr_factor=0.3
    )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)

    # ==== STEP 4: Evaluate on Test Set ====
    print("\n" + "=" * 60)
    print("STEP 4: EVALUATION ON TEST SET")
    print("=" * 60)

    criterion_eval = nn.BCELoss(reduction='none')
    test_loss, test_acc, test_auc, y_pred_proba, y_true_list = evaluate(
        model, test_loader, criterion_eval, class_weights_tensor, DEVICE
    )

    print(f"\n  Test Loss:     {test_loss:.4f}")
    print(f"  Test Accuracy: {test_acc:.4f}")
    print(f"  Test AUC:      {test_auc:.4f}")

    y_pred = [1 if p >= 0.5 else 0 for p in y_pred_proba]
    y_true_int = [int(t) for t in y_true_list]

    print(f"\n  Classification Report:")
    print(classification_report(y_true_int, y_pred, target_names=['Real', 'Fake']))

    # Confusion Matrix
    cm = confusion_matrix(y_true_int, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
    plt.title('Confusion Matrix -- LSTM Video Detector (PyTorch)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('lstm_confusion_matrix_pt.png', dpi=150)
    print(f"  Saved: lstm_confusion_matrix_pt.png")

    # Training History Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for idx, metric in enumerate(['accuracy', 'loss', 'auc']):
        ax = axes[idx]
        ax.plot(history[metric], 'b-', label=f'Train {metric}')
        ax.plot(history[f'val_{metric}'], 'r-', label=f'Val {metric}')
        ax.set_title(f'LSTM -- {metric.upper()}', fontsize=12)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric.capitalize())
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('lstm_training_history_pt.png', dpi=150)
    print("  Saved: lstm_training_history_pt.png")

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true_int, y_pred_proba)
    roc_auc = sk_auc(fpr, tpr)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='blue', lw=2, label=f'LSTM ROC (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', label='Random baseline')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve -- LSTM Deepfake Video Detector (PyTorch)')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('lstm_roc_curve_pt.png', dpi=150)
    print(f"  ROC AUC: {roc_auc:.4f}")
    print(f"  Saved: lstm_roc_curve_pt.png")

    # Save History
    with open(HISTORY_SAVE_PATH, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"  Saved: {HISTORY_SAVE_PATH}")

    print("\n" + "=" * 60)
    print("LSTM TRAINING -- FINAL RESULTS (PyTorch)")
    print("=" * 60)
    print(f"  Model saved:    {LSTM_SAVE_PATH}")
    print(f"  Test Loss:      {test_loss:.4f}")
    print(f"  Test Accuracy:  {test_acc:.4f}")
    print(f"  Test AUC:       {test_auc:.4f}")
    print(f"  ROC AUC:        {roc_auc:.4f}")
    print("=" * 60)

    # ==== Combined CNN + LSTM Test ====
    TOTAL_SAMPLES = 20
    SAMPLES_PER_CLASS = TOTAL_SAMPLES // 2

    print(f"\n" + "=" * 60)
    print("COMBINED CNN + LSTM TEST ON INDIVIDUAL VIDEOS")
    print(f"  Fusion: {LSTM_WEIGHT}x LSTM + {CNN_WEIGHT}x CNN")
    print("=" * 60)

    all_real = sorted(glob.glob(os.path.join(REAL_VIDEO_DIR, "*.mp4")))
    all_fake = sorted(glob.glob(os.path.join(FAKE_VIDEO_DIR, "*.mp4")))

    n_real = min(len(all_real), SAMPLES_PER_CLASS)
    n_fake = min(len(all_fake), SAMPLES_PER_CLASS)
    test_real_vids = random.sample(all_real, n_real)
    test_fake_vids = random.sample(all_fake, n_fake)

    true_labels = []
    lstm_preds_list = []
    cnn_preds_list = []
    comb_preds_list = []

    print("\n--- PROCESSING REAL VIDEOS ---")
    for i, vid in enumerate(test_real_vids):
        name = os.path.basename(vid)
        print(f"  [{i+1}/{n_real}] {name}...", end=" ")
        res = process_video_combined(vid, model)
        if res:
            lstm_sc, cnn_sc, comb_sc = res
            true_labels.append(0)
            lstm_preds_list.append(1 if lstm_sc >= 0.5 else 0)
            cnn_preds_list.append(1 if cnn_sc >= 0.5 else 0)
            comb_preds_list.append(1 if comb_sc >= 0.5 else 0)
            correct = "CORRECT" if comb_sc < 0.5 else "WRONG"
            print(f"LSTM={lstm_sc:.3f} CNN={cnn_sc:.3f} Combined={comb_sc:.3f} -> {correct}")
        else:
            print("SKIPPED (not enough faces)")

    print("\n--- PROCESSING FAKE VIDEOS ---")
    for i, vid in enumerate(test_fake_vids):
        name = os.path.basename(vid)
        print(f"  [{i+1}/{n_fake}] {name}...", end=" ")
        res = process_video_combined(vid, model)
        if res:
            lstm_sc, cnn_sc, comb_sc = res
            true_labels.append(1)
            lstm_preds_list.append(1 if lstm_sc >= 0.5 else 0)
            cnn_preds_list.append(1 if cnn_sc >= 0.5 else 0)
            comb_preds_list.append(1 if comb_sc >= 0.5 else 0)
            correct = "CORRECT" if comb_sc >= 0.5 else "WRONG"
            print(f"LSTM={lstm_sc:.3f} CNN={cnn_sc:.3f} Combined={comb_sc:.3f} -> {correct}")
        else:
            print("SKIPPED (not enough faces)")

    print("\n" + "=" * 60)
    print("RANDOM SAMPLE TEST RESULTS")
    print("=" * 60)

    if true_labels:
        lstm_acc = accuracy_score(true_labels, lstm_preds_list)
        cnn_acc = accuracy_score(true_labels, cnn_preds_list)
        comb_acc = accuracy_score(true_labels, comb_preds_list)

        print(f"\n  Videos tested: {len(true_labels)}")
        print(f"  LSTM Accuracy:     {lstm_acc*100:.1f}%")
        print(f"  CNN Accuracy:      {cnn_acc*100:.1f}%")
        print(f"  Combined Accuracy: {comb_acc*100:.1f}%  <- (0.6x LSTM + 0.4x CNN)")

        cm_combined = confusion_matrix(true_labels, comb_preds_list)
        print(f"\n  Confusion Matrix (Combined):")
        print(f"                   Predicted Real  Predicted Fake")
        print(f"    Actual Real      {cm_combined[0][0]:>8}       {cm_combined[0][1]:>8}")
        print(f"    Actual Fake      {cm_combined[1][0]:>8}       {cm_combined[1][1]:>8}")

        print(f"\n  Classification Report (Combined):")
        print(classification_report(true_labels, comb_preds_list, target_names=['Real', 'Fake']))
    else:
        print("  No videos were successfully processed.")

    # Single video test
    print("\n" + "=" * 60)
    print("SINGLE VIDEO TEST")
    print("=" * 60)
    try:
        VIDEO_PATH = os.path.join(REAL_VIDEO_DIR, os.listdir(REAL_VIDEO_DIR)[0])
        print(f"Testing: {os.path.basename(VIDEO_PATH)}")
        print("-" * 40)
        result = process_video_combined(VIDEO_PATH, model)
        if result:
            lstm_sc, cnn_sc, comb_sc = result
            label = "FAKE" if comb_sc >= 0.5 else "REAL"
            confidence = comb_sc if comb_sc >= 0.5 else (1 - comb_sc)
            print(f"  LSTM score:     {lstm_sc:.4f}")
            print(f"  CNN score:      {cnn_sc:.4f}")
            print(f"  Combined score: {comb_sc:.4f}")
            print(f"\n  Prediction: {label} ({confidence*100:.1f}% confident)")
        else:
            print("  Could not process video (not enough faces detected)")
    except Exception as e:
        print(f"  Single video test skipped: {e}")

    print("\n" + "=" * 60)
    print("ALL DONE!")
    print("=" * 60)


# ============================================================
# Entry Point -- required for Windows multiprocessing
# ============================================================
if __name__ == '__main__':
    main()
