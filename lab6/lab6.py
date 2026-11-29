import glob
import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import keras
from keras import layers
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

# 1. ЗАГРУЗКА ДАННЫХ (UCI CMU Face Images — определение направления взгляда)
POSES = ["left", "right", "straight", "up"]
files = sorted(glob.glob("faces_4/*/*_4.pgm"))

X = np.array([np.asarray(Image.open(f), dtype="float32") / 255.0 for f in files])[..., None]
y = np.array([POSES.index(os.path.basename(f).split("_")[1]) for f in files], dtype="int64")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape} | Test: {X_test.shape} | Классы: {POSES}")

# 2. СОЗДАНИЕ И ОБУЧЕНИЕ СВЕРТОЧНОЙ СЕТИ (Keras)
keras.utils.set_random_seed(42)
model = keras.Sequential([
    layers.Input(shape=(30, 32, 1)),
    layers.Conv2D(16, (3, 3), padding="same", activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dropout(0.25),
    layers.Dense(64, activation="relu"),
    layers.Dense(len(POSES), activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

hist = model.fit(X_train, y_train, validation_split=0.15, epochs=25, batch_size=32, verbose=2)

# 3. ОЦЕНКА И СОХРАНЕНИЕ МОДЕЛИ
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Loss = {loss:.4f} | Test Accuracy = {acc:.4f}")

model.save("cnn_faces.keras")
print("Модель сохранена: cnn_faces.keras")

# 4. ГРАФИКИ ОБУЧЕНИЯ И ПРИМЕРЫ РАСПОЗНАВАНИЯ
y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(hist.history["loss"], label="Train")
axes[0].plot(hist.history["val_loss"], label="Val")
axes[0].set(title="Loss", xlabel="Эпоха", ylabel="Loss"); axes[0].legend(); axes[0].grid(True)

axes[1].plot(hist.history["accuracy"], label="Train")
axes[1].plot(hist.history["val_accuracy"], label="Val")
axes[1].set(title=f"Accuracy (Test = {acc:.4f})", xlabel="Эпоха", ylabel="Accuracy")
axes[1].legend(); axes[1].grid(True)

axes[2].axis("off")
axes[2].set_title("Примеры предсказаний (Test)")
for i in range(4):
    sub = fig.add_axes([0.69 + (i % 2) * 0.14, 0.50 - (i // 2) * 0.40, 0.12, 0.32])
    sub.imshow(X_test[i, :, :, 0], cmap="gray")
    sub.set_title(f"{POSES[y_test[i]]} / {POSES[y_pred[i]]}", fontsize=9,
                  color="green" if y_test[i] == y_pred[i] else "red")
    sub.axis("off")

plt.savefig("training.png", dpi=130)
plt.show()
