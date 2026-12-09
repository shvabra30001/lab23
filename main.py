"""Лабораторная работа 23: компьютерное зрение и распознавание цифр."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
import joblib


def save_comparison(image, blurred, path, title):
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    for ax, data, name in zip(axes, (image, blurred), ("Original", "Blur")):
        ax.imshow(data, cmap="gray", vmin=0, vmax=16)
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def blur_inner_pixels(image):
    """Сгладить внутренние пиксели, сохранив исходные края."""
    blurred = image.copy()
    for row in range(1, 7):
        for col in range(1, 7):
            patch = image[row - 1 : row + 2, col - 1 : col + 2]
            blurred[row, col] = patch.mean()
    return blurred


def main():
    digits = load_digits()

    # Шаг 1. Посмотрите на пиксели.
    img = digits.images[0]
    print("Шаг 1 — форма:", img.shape, "метка:", digits.target[0])
    print(img)
    print("Число признаков:", img.ravel().size)

    # Шаг 2. Примените фильтр.
    blur = blur_inner_pixels(img)
    save_comparison(img, blur, "pixels.png", "Цифра 0: исходное изображение и сглаживание")
    print("Шаг 2 — pixels.png сохранён.")

    # Шаг 3. Обучите и проверьте распознаватель.
    X_train, X_test, y_train, y_test = train_test_split(
        digits.data / 16,
        digits.target,
        test_size=0.25,
        stratify=digits.target,
        random_state=42,
    )
    model = MLPClassifier(
        hidden_layer_sizes=(32,),
        max_iter=300,
        random_state=42,
        early_stopping=True,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, pred)
    matrix = confusion_matrix(y_test, pred)
    print("Шаг 3 — Accuracy:", round(accuracy, 3))
    print("Матрица ошибок:\n", matrix)
    joblib.dump(model, "digits_model.joblib")
    restored = joblib.load("digits_model.joblib")
    print("Первая цифра после загрузки модели:", restored.predict(X_test[:1])[0])

    wrong = np.flatnonzero(pred != y_test)
    if len(wrong):
        first_wrong = wrong[0]
        fig, ax = plt.subplots(figsize=(3, 3))
        ax.imshow(X_test[first_wrong].reshape(8, 8), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Правильный класс {y_test[first_wrong]}, прогноз {pred[first_wrong]}")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig("mistake.png", dpi=150)
        plt.close(fig)
        print(
            "Первая ошибка:",
            f"тестовый индекс {first_wrong}, правильно {y_test[first_wrong]}, прогноз {pred[first_wrong]}.",
        )
    else:
        fig, ax = plt.subplots(figsize=(3, 3))
        ax.text(0.5, 0.5, "Ошибок нет", ha="center", va="center")
        ax.axis("off")
        fig.savefig("mistake.png", dpi=150)
        plt.close(fig)
        print("На тестовой выборке ошибок нет.")

    # Задание 1. Другой пиксельный пример: запись с индексом 8.
    image_8 = digits.images[8]
    blur_8 = blur_inner_pixels(image_8)
    save_comparison(image_8, blur_8, "pixels_8.png", f"Запись 8: класс {digits.target[8]}")
    print("Задание 1 — запись 8, правильный класс:", digits.target[8])
    print("pixels_8.png сохранён.")

    # Задание 2. Сравнение прогноза для исходной и сглаженной цифры.
    original_prediction = restored.predict((image_8 / 16).reshape(1, -1))[0]
    blur_prediction = restored.predict((blur_8 / 16).reshape(1, -1))[0]
    print(
        "Задание 2 — класс записи 8:",
        digits.target[8],
        "| прогноз исходной:",
        original_prediction,
        "| прогноз сглаженной:",
        blur_prediction,
    )

    # Задание 3. Галерея первых четырёх ошибок (незаполненные панели пустые).
    fig, axes = plt.subplots(2, 2, figsize=(7, 7))
    for ax, test_index in zip(axes.ravel(), wrong[:4]):
        ax.imshow(X_test[test_index].reshape(8, 8), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Правильно: {y_test[test_index]}, прогноз: {pred[test_index]}")
        ax.axis("off")
    for ax in axes.ravel()[len(wrong[:4]) :]:
        ax.axis("off")
    fig.suptitle("Ошибки классификатора (до 4 примеров)")
    fig.tight_layout()
    fig.savefig("errors.png", dpi=150)
    plt.close(fig)
    print("Задание 3 — ошибок в тесте:", len(wrong), "| в errors.png показано:", min(4, len(wrong)))

    # Мини-челлендж. Смесь двух разных цифр — пограничный вход без однозначной метки.
    # До запроса модели ожидаем класс 8: в смеси сохраняются замкнутые области восьмёрки.
    test_3 = np.flatnonzero(y_test == 3)[0]
    test_8 = np.flatnonzero(y_test == 8)[0]
    boundary = ((X_test[test_3] + X_test[test_8]) / 2).reshape(1, -1)
    boundary_prediction = restored.predict(boundary)[0]
    print(
        "Мини-челлендж — до запуска ожидание: 8; прогноз смеси цифр 3 и 8:",
        boundary_prediction,
        "(однозначной правильной метки у смеси нет).",
    )
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.imshow(boundary.reshape(8, 8), cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"Смесь 3 и 8 — прогноз {boundary_prediction}")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig("boundary_case.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
