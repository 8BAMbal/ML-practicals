import os
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import MobileNetV2
import config

os.makedirs(config.MODEL_DIR, exist_ok=True)
BATCH, AUTOTUNE = 32, tf.data.AUTOTUNE


def load(split):
    return tf.keras.utils.image_dataset_from_directory(
        f"data/image/{split}", image_size=config.IMG_SIZE, batch_size=BATCH,
        label_mode="binary", shuffle=(split == "train"), seed=42)


def blur(x):                                   # light Gaussian blur on a batch
    k = tf.constant([1., 2., 1.])
    k = tf.tensordot(k, k, axes=0)
    k = k / tf.reduce_sum(k)
    k = tf.tile(k[:, :, None, None], [1, 1, 3, 1])
    return tf.nn.depthwise_conv2d(x, k, [1, 1, 1, 1], "SAME")


aug = tf.keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(0.05)])


def augment(x, y):                             # flip + rotation + Gaussian blur
    x = aug(x, training=True)
    x = tf.cond(tf.random.uniform([]) < 0.3, lambda: blur(x), lambda: x)
    return x, y


train_ds = load("train")
print("Classes:", train_ds.class_names)        # ['fake', 'real'] -> real = 1
train_ds = train_ds.map(augment, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
val_ds = load("val").prefetch(AUTOTUNE)
test_ds = load("test").prefetch(AUTOTUNE)

base = MobileNetV2(input_shape=(*config.IMG_SIZE, 3), include_top=False, weights="imagenet")
base.trainable = False                         # frozen, as in the paper

inputs = layers.Input(shape=(*config.IMG_SIZE, 3))
x = layers.Rescaling(1 / 127.5, offset=-1)(inputs)          # paper: scaled by 1/255
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)

model = models.Model(inputs, outputs)
model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
              loss="binary_crossentropy", metrics=["accuracy"])

hist = model.fit(train_ds, validation_data=val_ds, epochs=10, callbacks=[
    callbacks.EarlyStopping(patience=3, restore_best_weights=True),
    callbacks.ModelCheckpoint(config.IMAGE_MODEL_PATH, save_best_only=True)])

loss, acc = tf.keras.models.load_model(config.IMAGE_MODEL_PATH).evaluate(test_ds)
print(f"TEST accuracy: {acc:.4f}  loss: {loss:.4f}")

plt.plot(hist.history["accuracy"], label="Train")
plt.plot(hist.history["val_accuracy"], label="Val")
plt.xlabel("Epochs"); plt.ylabel("Accuracy"); plt.title("Accuracy Graph"); plt.legend()
plt.savefig("image_accuracy.png", dpi=150)