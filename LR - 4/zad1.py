import cv2
import numpy as np
import matplotlib.pyplot as plt

# Функция для загрузки изображения и преобразования в полутоновое
def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print("Ошибка загрузки изображения!")
        return None
    return image

# Функция для отображения изображения с пояснением
def display_image(image, title="Image"):
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis('off')
    plt.show()

# Функция для создания расфокусированной копии (нерезкой маски)
def create_blurred_image(image, kernel_size=(15, 15)):
    blurred_image = cv2.GaussianBlur(image, kernel_size, 0)
    return blurred_image

# Функция для вычисления разностного изображения
def compute_difference_image(original, blurred):
    return cv2.subtract(original, blurred)

# Функция для повышения резкости методом нерезкой маски
def sharpen_image(original, difference, k):
    return cv2.addWeighted(original, 1.0, difference, k, 0)

# Функция для построения профилей изображений
def plot_profiles(original, blurred, difference, sharpened, row):
    plt.figure(figsize=(12, 6))
    plt.plot(original[row, :, 0], label='Original')
    plt.plot(blurred[row, :, 0], label='Blurred')
    plt.plot(difference[row, :, 0], label='Difference')
    plt.plot(sharpened[row, :, 0], label='Sharpened')
    plt.title(f"Profiles of Row {row}")
    plt.xlabel("Pixel Index")
    plt.ylabel("Intensity")
    plt.legend()
    plt.grid(True)
    plt.show()

# Основная программа
def main():
    image_path = "aero_1_ok.jpg"
    profile_row = 200

    original_image = load_image(image_path)
    if original_image is None:
        return

    # Отображение исходного изображения
    display_image(original_image, "Original")

    # Создание расфокусированной копии (нерезкой маски)
    blurred_image = create_blurred_image(original_image, kernel_size=(15, 15))
    display_image(blurred_image, "Blurred Image")

    # Вычисление разностного изображения
    difference_image = compute_difference_image(original_image, blurred_image)
    display_image(difference_image, "Difference Image")

    k=2.5
    sharpened_image = sharpen_image(original_image, difference_image, k)
    display_image(sharpened_image, f"Sharpened Image, k={k}")

    # Построение профилей всех изображений для заданной строки
    plot_profiles(original_image, blurred_image, difference_image, sharpened_image, profile_row)

if __name__ == "__main__":
    main()
