import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models, callbacks
import config
from detectors.audio_detector import load_clips, extract_features

os.makedirs(config.MODEL_DIR, exist_ok=True)
X, y, groups = [], [], []
file_id = 0
for label, name in [(0, "fake"), (1, "real")]:           # fake=0, real=1
    folder = os.path.join("data", "audio", name)
    for f in sorted(os.listdir(folder)):
        if not f.lower().endswith((".wav", ".flac", ".mp3", ".ogg")):
            continue
        try:
            for clip in load_clips(os.path.join(folder, f)):
                X.append(extract_features(clip)); y.append(label); groups.append(file_id)
            file_id += 1
        except Exception as e:
            print("Skipped", f, e)

X, y, groups = np.array(X), np.array(y), np.array(groups)
print("Clips:", X.shape, "| per class:", np.bincount(y), "| source files:", file_id)

# Split by SOURCE FILE so clips from one recording never appear in both sets
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr, va = next(gss.split(X, y, groups))
cw = dict(enumerate(compute_class_weight("balanced", classes=np.array([0, 1]), y=y[tr])))

norm = layers.Normalization()
norm.adapt(X[tr])

model = models.Sequential([
    layers.Input(shape=(X.shape[1],)),
    norm,
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(64, activation="relu"),
    layers.Dense(1, activation="sigmoid"),                # probability of REAL
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

hist = model.fit(X[tr], y[tr], validation_data=(X[va], y[va]), epochs=40, batch_size=32,
                 class_weight=cw, callbacks=[
                     callbacks.EarlyStopping(patience=6, restore_best_weights=True),
                     callbacks.ModelCheckpoint(config.AUDIO_MODEL_PATH, save_best_only=True)])

plt.plot(hist.history["accuracy"], label="Train")
plt.plot(hist.history["val_accuracy"], label="Val")
plt.xlabel("Epochs"); plt.ylabel("Accuracy"); plt.title("Accuracy Graph"); plt.legend()
plt.savefig("audio_accuracy.png", dpi=150)