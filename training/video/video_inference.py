import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from mtcnn import MTCNN
from concurrent.futures import ThreadPoolExecutor

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

XCEPTION_PATH = os.path.join(BASE_DIR, 'xception_model_finetuned.h5')
LSTM_PATH     = os.path.join(BASE_DIR, 'lstm_deepfake_model.h5')

VIDEO_PATH = r'/media/user/6877-8AA0/celeb-df/Celeb-synthesis/id0_id20_0007.mp4'

IMAGE_SIZE        = (224, 224)
MAX_SEQ_LENGTH    = 20
BATCH_SIZE        = 16
FRAME_SAMPLE_RATE = 10
FEATURE_DIM       = 2048

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ── LOAD MODELS ───────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("LOADING AI MODELS...")
print("=" * 60)

print("- Loading MTCNN...", end=" ", flush=True)
detector = MTCNN()
print("Done.")

# Xception
if not os.path.exists(XCEPTION_PATH):
    raise FileNotFoundError(
        f"\nCould not find: {XCEPTION_PATH}\n"
        f"Files in folder: {os.listdir(BASE_DIR)}"
    )

print(f"- Loading Xception from: {XCEPTION_PATH}")
try:
    base_model = load_model(XCEPTION_PATH, compile=False)

    feature_extractor = None
    last_layer_name = base_model.layers[-1].name

    for layer in reversed(base_model.layers):
        if layer.name == last_layer_name:
            continue
        try:
            shape = tuple(layer.output.shape)
        except Exception:
            continue
        if len(shape) == 2 and shape[1] is not None and int(shape[1]) > 1:
            try:
                feature_extractor = Model(inputs=base_model.input, outputs=layer.output)
                FEATURE_DIM = int(shape[1])
                print(f"  -> Feature layer: '{layer.name}'  dim={FEATURE_DIM}")
                break
            except Exception:
                continue

    if feature_extractor is None:
        fallback = base_model.layers[-2]
        feature_extractor = Model(inputs=base_model.input, outputs=fallback.output)
        FEATURE_DIM = int(tuple(fallback.output.shape)[-1])
        print(f"  -> Fallback feature layer: '{fallback.name}'  dim={FEATURE_DIM}")

except Exception as e:
    raise RuntimeError(f"Failed to load Xception: {e}")

# LSTM
if not os.path.exists(LSTM_PATH):
    raise FileNotFoundError(
        f"\nCould not find: {LSTM_PATH}\n"
        f"Files in folder: {os.listdir(BASE_DIR)}"
    )

print(f"- Loading LSTM from: {LSTM_PATH}")
try:
    class LSTMCompat(tf.keras.layers.LSTM):
        def __init__(self, *args, **kwargs):
            kwargs.pop('time_major', None)
            super().__init__(*args, **kwargs)

    lstm_model = load_model(
        LSTM_PATH,
        custom_objects={'LSTM': LSTMCompat},
        compile=False
    )
    lstm_in = lstm_model.input_shape
    print(f"  -> LSTM input shape: {lstm_in}")

    if len(lstm_in) == 3:
        if lstm_in[1] is not None:
            MAX_SEQ_LENGTH = lstm_in[1]
        if lstm_in[2] is not None:
            FEATURE_DIM = lstm_in[2]
    print(f"  -> MAX_SEQ_LENGTH={MAX_SEQ_LENGTH}, FEATURE_DIM={FEATURE_DIM}")

except Exception as e:
    raise RuntimeError(f"Failed to load LSTM: {e}")

print("\nAll models loaded.\n")

# ── HELPERS ───────────────────────────────────────────────────────────────────

def extract_frames(video_path, sample_rate=FRAME_SAMPLE_RATE):
    if not os.path.exists(video_path):
        print(f"  ERROR: Video not found: {video_path}")
        return []

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ERROR: Cannot open video: {video_path}")
        print("  Ubuntu fix:  sudo apt install ffmpeg ubuntu-restricted-extras")
        return []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS)
    print(f"  -> {total} frames @ {fps:.1f} fps | sampling every {sample_rate}th")

    frames, count = [], 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if count % sample_rate == 0:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        count += 1
    cap.release()
    return frames


def detect_face(frame):
    try:
        hits = detector.detect_faces(frame)
        if not hits:
            return None
        best = max(hits, key=lambda d: d['confidence'])
        x, y, w, h = best['box']
        x, y = max(0, x), max(0, y)
        face = frame[y:y + h, x:x + w]
        if face.size == 0:
            return None
        return cv2.resize(face, IMAGE_SIZE)
    except Exception:
        return None


def preprocess_faces(faces):
    if not faces:
        return np.empty((0, *IMAGE_SIZE, 3), dtype=np.float32)
    return np.stack([
        tf.keras.applications.xception.preprocess_input(f.astype(np.float32))
        for f in faces
    ])


def extract_features(batch):
    if batch.shape[0] == 0:
        return np.empty((0, FEATURE_DIM), dtype=np.float32)
    feats = feature_extractor.predict(batch, verbose=0, batch_size=BATCH_SIZE)
    if feats.ndim > 2:
        feats = feats.reshape(feats.shape[0], -1)
    return feats


def prepare_sequence(features):
    n = features.shape[0]
    if n == 0:
        return np.zeros((1, MAX_SEQ_LENGTH, FEATURE_DIM), dtype=np.float32)
    if n >= MAX_SEQ_LENGTH:
        seq = features[:MAX_SEQ_LENGTH]
    else:
        pad = np.zeros((MAX_SEQ_LENGTH - n, FEATURE_DIM), dtype=np.float32)
        seq = np.vstack([features, pad])
    return seq[np.newaxis]


# ── MAIN PREDICTION ───────────────────────────────────────────────────────────

def predict(video_path):
    print("=" * 60)
    print(f"ANALYZING: {os.path.basename(video_path)}")
    print("=" * 60)

    print("[1/6] Extracting frames...")
    frames = extract_frames(video_path)
    if not frames:
        return "ERROR"
    print(f"  -> {len(frames)} frames")

    print("[2/6] Detecting faces...")
    with ThreadPoolExecutor(max_workers=4) as ex:
        faces = [f for f in ex.map(detect_face, frames) if f is not None]
    print(f"  -> {len(faces)} faces found")

    if len(faces) < 2:
        print("  -> Too few faces — returning UNCERTAIN")
        return "UNCERTAIN"

    print("[3/6] Preprocessing...")
    batch = preprocess_faces(faces)
    print(f"  -> Batch: {batch.shape}")

    print("[4/6] Extracting CNN features...")
    features = extract_features(batch)
    print(f"  -> Features: {features.shape}")

    print("[5/6] Preparing LSTM sequence...")
    sequence = prepare_sequence(features)
    print(f"  -> Sequence: {sequence.shape}")

    print("[6/6] Running inference...")
    lstm_score = float(lstm_model.predict(sequence, verbose=0)[0][0])

    cnn_raw = base_model.predict(batch, verbose=0, batch_size=BATCH_SIZE)
    if cnn_raw.shape[1] == 2:
        cnn_score = float(np.mean(cnn_raw[:, 1]))
    else:
        cnn_score = float(np.mean(cnn_raw[:, 0]))

    final_score = 0.4 * cnn_score + 0.6 * lstm_score

    print("\n" + "-" * 40)
    print("          RESULTS")
    print("-" * 40)
    print(f"  CNN  score  : {cnn_score:.4f}")
    print(f"  LSTM score  : {lstm_score:.4f}")
    print(f"  Final score : {final_score:.4f}  (threshold 0.5)")
    print("-" * 40)

    return "FAKE" if final_score > 0.5 else "REAL"


# when run as a script, allow the user to override the video path
if __name__ == "__main__":
    import sys

    # command line argument takes precedence over the hardcoded path
    if len(sys.argv) > 1:
        VIDEO_PATH = sys.argv[1]

    if not os.path.exists(VIDEO_PATH):
        print(f"ERROR: Video not found: {VIDEO_PATH}")
        print("Please provide a valid file path as the first argument or update VIDEO_PATH in the script.")
        print("Usage: python video_inference.py /path/to/video.mp4")
        sys.exit(1)

    verdict = predict(VIDEO_PATH)
    icon = {"FAKE": "🔴", "REAL": "🟢"}.get(verdict, "🟡")
    print(f"\n{icon}  VERDICT: {verdict}\n")
