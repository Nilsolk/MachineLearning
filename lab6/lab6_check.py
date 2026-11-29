import glob
import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import keras
import numpy as np
from PIL import Image

POSES = ["left", "right", "straight", "up"]

model = keras.saving.load_model("cnn_faces.keras")
print("Модель cnn_faces.keras загружена.")


def predict_image(path):
    img = Image.open(path).convert("L").resize((32, 30))
    X = (np.asarray(img, dtype="float32") / 255.0).reshape(1, 30, 32, 1)
    probs = model.predict(X, verbose=0)[0]
    pred = int(np.argmax(probs))
    return POSES[pred], float(probs[pred]) * 100.0


while True:
    print("\n1 — Проверить точность на папке изображений (по умолчанию faces_4)")
    print("2 — Проверить одно изображение (.pgm / .png / .jpg)")
    print("3 — Проверить случайное изображение из faces_4")
    print("0 — Выход")
    cmd = input("Выбор: ").strip()

    if cmd == "1":
        folder = input("Папка [faces_4]: ").strip() or "faces_4"
        files = sorted(glob.glob(f"{folder}/**/*.pgm", recursive=True))
        X = np.array([np.asarray(Image.open(f).convert("L").resize((32, 30)), dtype="float32") / 255.0 for f in files])[..., None]
        y = np.array([POSES.index(os.path.basename(f).split("_")[1]) for f in files], dtype="int64")
        _, acc = model.evaluate(X, y, verbose=0)
        print(f"Точность на {len(files)} изображениях: {acc * 100:.2f}%")
    elif cmd == "2":
        path = input("Путь к файлу: ").strip()
        pose, conf = predict_image(path)
        print(f"Предсказание: {pose} ({conf:.2f}%)")
    elif cmd == "3":
        files = sorted(glob.glob("faces_4/*/*_4.pgm"))
        path = files[int(np.random.randint(0, len(files)))]
        true_pose = os.path.basename(path).split("_")[1]
        pose, conf = predict_image(path)
        print(f"Файл: {path} | Истина: {true_pose} | Предсказание: {pose} ({conf:.2f}%)")
    elif cmd == "0":
        break
