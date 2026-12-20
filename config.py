import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
MODEL_DIR = os.path.join(BASE_DIR, "models")
DB_PATH = os.path.join(BASE_DIR, "reality_lens.db")

IMAGE_MODEL_PATH = os.path.join(MODEL_DIR, "image_model.keras")
AUDIO_MODEL_PATH = os.path.join(MODEL_DIR, "audio_model.keras")
IMG_SIZE = (224, 224)

ALLOWED = {
    "image": {"jpg", "jpeg", "png", "webp"},
    "video": {"mp4", "avi", "mov", "mkv", "webm"},
    "audio": {"wav", "mp3", "flac", "ogg", "m4a"},
}
MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100 MB

AUDIO_SR = 16000
N_MFCC = 40
CLIP_SECONDS = 4
VIDEO_FRAME_STEP = 10      # every 10th frame
MAX_VIDEO_FRAMES = 60      # speed cap for long videos