def build_result(fake_prob, details=None):
    label = "FAKE" if fake_prob >= 0.5 else "REAL"
    confidence = fake_prob if label == "FAKE" else 1 - fake_prob
    return {
        "label": label,
        "confidence": round(confidence * 100, 2),
        "fake_probability": round(fake_prob * 100, 2),
        "details": details or {},
    }