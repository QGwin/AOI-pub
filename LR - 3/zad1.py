import cv2
import numpy as np
import matplotlib.pyplot as plt

# Функция для вычисления первой производной профиля
def first_derivative(profile):
    return np.diff(profile)

# Функция для вычисления второй производной профиля
def second_derivative(profile):
    return np.diff(profile, n=2)

# Загрузка изображения и преобразование в полутоновое
def load_and_convert_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print("Ошибка загрузки изображения!")
        return None
    if len(image.shape) == 3:  # Если изображение цветное
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image / 255.0

# Вывод изображения с пояснением
def display_image(image, title="Image"):
    plt.imshow(image, cmap='gray')
    plt.title(title)
    plt.axis('off')
    plt.show()

# Основная программа
def main():
    image_path = "test_diff.bmp" 
    profile_row = 52

    image = load_and_convert_image(image_path)
    if image is None:
        return

    display_image(image, "Original")

    # Профиль строки исходного изображения
    profile = image[profile_row, :]
    plt.figure(figsize=(10, 5))
    plt.plot(profile)
    plt.title(f"Profile of Row {profile_row}")
    plt.xlabel("Pixel Index")
    plt.ylabel("Brightness")
    plt.grid(True)
    plt.show()

    # Первая производная профиля
    first_deriv = first_derivative(profile)
    plt.figure(figsize=(10, 5))
    plt.plot(first_deriv)
    plt.title(f"First Derivative of Profile Row {profile_row}")
    plt.xlabel("Pixel Index")
    plt.ylabel("First Derivative")
    plt.grid(True)
    plt.show()

    # Модуль первой производной профиля
    abs_first_deriv = np.abs(first_deriv)
    plt.figure(figsize=(10, 5))
    plt.plot(abs_first_deriv)
    plt.title(f"Absolute First Derivative of Profile Row {profile_row}")
    plt.xlabel("Pixel Index")
    plt.ylabel("Absolute First Derivative")
    plt.grid(True)
    plt.show()

    # Вторая производная профиля
    second_deriv = second_derivative(profile)
    plt.figure(figsize=(10, 5))
    plt.plot(second_deriv)
    plt.title(f"Second Derivative of Profile Row {profile_row}")
    plt.xlabel("Pixel Index")
    plt.ylabel("Second Derivative")
    plt.grid(True)
    plt.show()

    # Модуль второй производной профиля
    abs_second_deriv = np.abs(second_deriv)
    plt.figure(figsize=(10, 5))
    plt.plot(abs_second_deriv)
    plt.title(f"Absolute Second Derivative of Profile Row {profile_row}")
    plt.xlabel("Pixel Index")
    plt.ylabel("Absolute Second Derivative")
    plt.grid(True)
    plt.show()

    # Анализ производных
    print("Анализ производных:")
    print("Первая производная:")
    print("- Характеризует скорость изменения яркости.")
    print("- Отрицательные значения указывают на уменьшение яркости, положительные — на увеличение.")
    print("Модуль первой производной:")
    print("- Указывает на величину изменения яркости независимо от направления.")
    print("- Разрывы видны как пики на графике модуля первой производной.")
    print("Вторая производная:")
    print("- Характеризует ускорение изменения яркости.")
    print("- Положительные значения указывают на вогнутость, отрицательные — на выпуклость.")
    print("Модуль второй производной:")
    print("- Подчеркивает резкие изменения на разрывах, пик указывает на место резкого изменения кривизны яркости.")

if __name__ == "__main__":
    main()
