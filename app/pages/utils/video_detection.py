"""
Video Deepfake Detection Utility for Streamlit App
Uses: Xception CNN (feature extraction) + LSTM for temporal analysis
"""

import os
import cv2
import numpy as np
import tensorflow as tf
import tf_keras as legacy_keras
from mtcnn import MTCNN
import tempfile

# --- Configuration ---
IMAGE_SIZE = (224, 224)
MAX_SEQ_LENGTH = 20
FEATURE_DIM = 2048
BATCH_SIZE = 16
FRAME_SAMPLE_RATE = 10
LSTM_WEIGHT = 0.6
CNN_WEIGHT = 0.4

# Get base directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Model paths (all models in models/ directory)
# Original Xception (Keras 2 .h5) for feature extraction - matches LSTM training
XCEPTION_PATH = os.path.join(BASE_DIR, 'models', 'xception_model.h5')
LSTM_PATH = os.path.join(BASE_DIR, 'models', 'lstm_deepfake_model.h5')

# Global model holders (loaded once)
_detector = None
_feature_extractor = None
_lstm_model = None
_cnn_model = None


def _get_detector():
    """Load MTCNN face detector (singleton)"""
    global _detector
    if _detector is None:
        _detector = MTCNN()
    return _detector


def _get_models():
    """Load Xception feature extractor and LSTM model (singleton)
    Uses tf_keras (legacy Keras 2) to load old .h5 format models.
    """
    global _feature_extractor, _lstm_model, _cnn_model

    if _feature_extractor is not None and _lstm_model is not None:
        return _feature_extractor, _lstm_model, _cnn_model

    # Load Xception (using legacy Keras 2 for old .h5 format compatibility)
    if not os.path.exists(XCEPTION_PATH):
        raise FileNotFoundError(f"Xception model not found at: {XCEPTION_PATH}")

    cnn_model = legacy_keras.models.load_model(XCEPTION_PATH, compile=False)

    # Find the feature extraction layer (GlobalAveragePooling or similar)
    feature_layer_name = None
    for layer in reversed(cnn_model.layers):
        if 'global_average' in layer.name or 'flatten' in layer.name:
            feature_layer_name = layer.name
            break
        if isinstance(layer, (legacy_keras.layers.Dense, legacy_keras.layers.Dropout,
                              legacy_keras.layers.Activation, legacy_keras.layers.BatchNormalization)):
            continue
        if feature_layer_name is None and 'pool' in layer.name:
            feature_layer_name = layer.name
            break

    if feature_layer_name is None:
        feature_layer_name = cnn_model.layers[-2].name

    feature_extractor = legacy_keras.Model(
        inputs=cnn_model.input,
        outputs=cnn_model.get_layer(feature_layer_name).output
    )

    # Load LSTM (using legacy Keras 2 for old .h5 format compatibility)
    if not os.path.exists(LSTM_PATH):
        raise FileNotFoundError(f"LSTM model not found at: {LSTM_PATH}")

    lstm_model = legacy_keras.models.load_model(LSTM_PATH, compile=False)

    _feature_extractor = feature_extractor
    _lstm_model = lstm_model
    _cnn_model = cnn_model

    return _feature_extractor, _lstm_model, _cnn_model


def _extract_frames(video_path, sample_rate=FRAME_SAMPLE_RATE):
    """Extract evenly-spaced frames from a video file"""
    frames = []
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if total_frames <= 0:
        cap.release()
        return []

    # Calculate step for even spacing
    step = max(1, total_frames // (MAX_SEQ_LENGTH * 2))

    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if count % step == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
        count += 1
        if len(frames) >= MAX_SEQ_LENGTH * 2:
            break

    cap.release()
    return frames


def _detect_and_crop_face(frame, detector):
    """Detect and crop the most confident face from a frame"""
    try:
        results = detector.detect_faces(frame)
        if not results:
            return None

        # Pick highest confidence face
        best = max(results, key=lambda r: r['confidence'])
        if best['confidence'] < 0.9:
            return None

        x, y, w, h = best['box']
        # Add 10% margin
        margin_w = int(w * 0.1)
        margin_h = int(h * 0.1)
        x1 = max(0, x - margin_w)
        y1 = max(0, y - margin_h)
        x2 = min(frame.shape[1], x + w + margin_w)
        y2 = min(frame.shape[0], y + h + margin_h)

        face = frame[y1:y2, x1:x2]
        if face.size == 0:
            return None

        face = cv2.resize(face, IMAGE_SIZE)
        return face
    except Exception:
        return None


def _preprocess_faces(faces):
    """Preprocess face crops for Xception input (scale to [-1, 1])"""
    if not faces:
        return np.array([])
    face_array = np.array(faces, dtype=np.float32)
    # Use legacy keras preprocess_input to match the model's training
    return legacy_keras.applications.xception.preprocess_input(face_array)


def _prepare_sequence(features, max_seq=MAX_SEQ_LENGTH, feat_dim=FEATURE_DIM):
    """Pad or truncate features to fixed sequence length"""
    if len(features) == 0:
        return np.zeros((1, max_seq, feat_dim))

    if len(features) >= max_seq:
        # Evenly sample frames
        indices = np.linspace(0, len(features) - 1, max_seq, dtype=int)
        sequence = features[indices]
    else:
        pad_width = max_seq - len(features)
        sequence = np.pad(features, ((0, pad_width), (0, 0)), mode='constant')

    return np.expand_dims(sequence, axis=0)


def predict_video(video_path, progress_callback=None):
    """
    Main video prediction function.

    Args:
        video_path: Path to the video file
        progress_callback: Optional function(step, total, message) for progress updates

    Returns:
        dict with keys:
            - prediction: 'Real' or 'Fake'
            - confidence: float (0-100)
            - cnn_score: float (0-1)
            - lstm_score: float (0-1)
            - combined_score: float (0-1)
            - frames_analyzed: int
            - faces_detected: int
            - thumbnail: numpy array (first detected face) or None
    """
    def _progress(step, total, msg):
        if progress_callback:
            progress_callback(step, total, msg)

    result = {
        'prediction': None,
        'confidence': 0.0,
        'cnn_score': 0.0,
        'lstm_score': 0.0,
        'combined_score': 0.0,
        'frames_analyzed': 0,
        'faces_detected': 0,
        'thumbnail': None
    }

    try:
        # Step 1: Load models
        _progress(1, 6, "Loading AI models...")
        feature_extractor, lstm_model, cnn_model = _get_models()
        detector = _get_detector()

        # Step 2: Extract frames
        _progress(2, 6, "Extracting frames from video...")
        frames = _extract_frames(video_path)
        result['frames_analyzed'] = len(frames)

        if len(frames) < 3:
            result['prediction'] = 'Error'
            result['confidence'] = 0.0
            return result

        # Step 3: Detect faces
        _progress(3, 6, "Detecting faces in frames...")
        faces = []
        for frame in frames:
            face = _detect_and_crop_face(frame, detector)
            if face is not None:
                faces.append(face)

        result['faces_detected'] = len(faces)

        if len(faces) < 3:
            result['prediction'] = 'Uncertain'
            result['confidence'] = 0.0
            return result

        # Save first face as thumbnail
        result['thumbnail'] = faces[0]

        # Step 4: Extract CNN features
        _progress(4, 6, "Analyzing faces with Xception CNN...")
        preprocessed = _preprocess_faces(faces)
        features = feature_extractor.predict(preprocessed, verbose=0, batch_size=BATCH_SIZE)

        # Flatten if needed
        if len(features.shape) > 2:
            features = features.reshape(features.shape[0], -1)

        # Step 5: LSTM temporal analysis
        _progress(5, 6, "Running temporal analysis (LSTM)...")
        sequence = _prepare_sequence(features)
        lstm_pred = float(lstm_model.predict(sequence, verbose=0)[0][0])

        # CNN frame-by-frame average
        cnn_preds = cnn_model.predict(preprocessed, verbose=0, batch_size=BATCH_SIZE)
        avg_cnn = float(np.mean(cnn_preds))

        # Step 6: Combined score
        _progress(6, 6, "Computing final verdict...")
        combined = (CNN_WEIGHT * avg_cnn) + (LSTM_WEIGHT * lstm_pred)

        result['cnn_score'] = avg_cnn
        result['lstm_score'] = lstm_pred
        result['combined_score'] = combined

        if combined > 0.5:
            result['prediction'] = 'Fake'
            result['confidence'] = combined * 100
        else:
            result['prediction'] = 'Real'
            result['confidence'] = (1 - combined) * 100

        return result

    except FileNotFoundError as e:
        result['prediction'] = 'Error'
        result['error'] = str(e)
        return result
    except Exception as e:
        result['prediction'] = 'Error'
        result['error'] = str(e)
        return result


def save_uploaded_video(uploaded_file):
    """Save a Streamlit UploadedFile to a temp file and return the path"""
    suffix = os.path.splitext(uploaded_file.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        return tmp.name


def cleanup_temp_file(path):
    """Remove a temporary file"""
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except Exception:
        pass
