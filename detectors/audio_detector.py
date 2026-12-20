import os
import numpy as np
import librosa
from tensorflow.keras.models import load_model
import config
from .common import build_result

_model = None


def _get_model():
    global _model
    if _model is None:
        if not os.path.exists(config.AUDIO_MODEL_PATH):
            raise FileNotFoundError("Audio model not found. Train it first: python train_audio.py")
        _model = load_model(config.AUDIO_MODEL_PATH)
    return _model


def load_clips(path, max_seconds=30):
    """Load audio, trim silence, normalize, and split into 4-second clips."""
    y, _ = librosa.load(path, sr=config.AUDIO_SR, duration=max_seconds)
    y, _ = librosa.effects.trim(y, top_db=30)
    if len(y) < config.AUDIO_SR:
        raise ValueError("Audio is too short (minimum 1 second of speech).")
    y = librosa.util.normalize(y)
    size = config.AUDIO_SR * config.CLIP_SECONDS
    clips = [y[i:i + size] for i in range(0, len(y), size)]
    if len(clips) > 1 and len(clips[-1]) < config.AUDIO_SR:
        clips = clips[:-1]
    return clips


def extract_features(clip):
    """MFCC mean + std over time -> a vector of 2 * N_MFCC values."""
    mfcc = librosa.feature.mfcc(y=clip, sr=config.AUDIO_SR, n_mfcc=config.N_MFCC)
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)]).astype("float32")


def analyze_audio(path):
    clips = load_clips(path)
    feats = np.stack([extract_features(c) for c in clips])
    p_real = _get_model().predict(feats, verbose=0).flatten()
    return build_result(float(np.mean(1.0 - p_real)), {
        "clips_analyzed": len(clips),
        "clips_flagged_fake": int(np.sum(p_real < 0.5)),
    })