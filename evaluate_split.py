import os, glob, sys
import numpy as np
import cv2
import tensorflow as tf
import config

MODEL = sys.argv[1] if len(sys.argv) > 1 else config.IMAGE_MODEL_PATH
print("Evaluating:", MODEL)
model = tf.keras.models.load_model(MODEL)
groups = {}

for label, name in [(0, "fake"), (1, "real")]:
    for p in glob.glob(f"data/image/test/{name}/*"):
        if not p.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        img = cv2.imread(p)
        if img is None:
            continue
        rgb = cv2.cvtColor(cv2.resize(img, config.IMG_SIZE), cv2.COLOR_BGR2RGB).astype("float32")
        g = "Video frames" if os.path.basename(p).startswith("vid_") else "Photo/StyleGAN images"
        groups.setdefault(g, {"x": [], "y": []})
        groups[g]["x"].append(rgb)
        groups[g]["y"].append(label)

for g, d in groups.items():
    x, y = np.array(d["x"]), np.array(d["y"])
    p_real = model.predict(x, batch_size=64, verbose=0).flatten()
    pred = (p_real >= 0.5).astype(int)
    acc = (pred == y).mean()
    real_ok = (pred[y == 1] == 1).mean()      # how many real ones were called real
    fake_ok = (pred[y == 0] == 0).mean()      # how many fake ones were caught
    print(f"{g}: {len(y)} images | accuracy {acc:.3f} | real called real {real_ok:.3f} | fakes caught {fake_ok:.3f}")