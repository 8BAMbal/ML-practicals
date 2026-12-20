import cv2
import config
from .face_utils import crop_face
from .image_detector import predict_fake_prob


def analyze_video(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not read the video file.")

    scores, faces, i = [], 0, 0
    while len(scores) < config.MAX_VIDEO_FRAMES:
        ok, frame = cap.read()
        if not ok:
            break
        if i % config.VIDEO_FRAME_STEP == 0:                 # every 10th frame
            face, found = crop_face(frame)
            faces += int(found)
            scores.append(predict_fake_prob(face))
        i += 1
    cap.release()

    if not scores:
        raise ValueError("No frames could be extracted from the video.")

    n = len(scores)
    fake_votes = sum(s >= 0.5 for s in scores)
    label = "FAKE" if fake_votes > n - fake_votes else "REAL"   # strict majority
    agree = max(fake_votes, n - fake_votes) / n
    avg_fake = sum(scores) / n
    return {
        "label": label,
        "confidence": round(agree * 100, 2),
        "fake_probability": round(avg_fake * 100, 2),        # average model score, not vote share
        "details": {
            "frames_analyzed": n,
            "frames_with_face": faces,
            "fake_votes": fake_votes,
            "real_votes": n - fake_votes,
            "average_fake_score": f"{avg_fake * 100:.1f}%",
            "highest_frame_fake_score": f"{max(scores) * 100:.1f}%",
        },
    }