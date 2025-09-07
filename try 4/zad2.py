import cv2
import numpy as np
import matplotlib.pyplot as plt

# Функция для загрузки изображения и преобразования в полутоновое
def load_image(image_path):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print("Ошибка загрузки изображения!")
        return None
    return image

# Функция для отображения изображения с пояснением
def display_image(image, title="Image"):
    plt.imshow(image, cmap='gray')
    plt.title(title)
    plt.axis('off')
    plt.show()

# Функция для применения фильтра Лапласа
def apply_laplacian_filter(image, kernel):
    laplacian_response = cv2.filter2D(image, -1, kernel)
    return laplacian_response

# Функция для коррекции резкости изображения
def sharpen_image(original, laplacian_response, alpha=1.0):
    sharpened_image = cv2.addWeighted(original, 1.0, laplacian_response, alpha, 0)
    return sharpened_image

# Функция для построения профилей изображений
def plot_profiles(original, sharpened, row):
    plt.figure(figsize=(12, 6))
    plt.plot(original[row, :], label='Original')
    plt.plot(sharpened[row, :], label='Sharpened')
    plt.title(f"Profiles of Row {row}")
    plt.xlabel("Pixel Index")
    plt.ylabel("Intensity")
    plt.legend()
    plt.grid(True)
    plt.show()

# Основная программа
def main():
    image_path = "micro_4_ok.jpg"
    profile_row = 200

    laplacian_kernel = np.array([[ 0, 1,  0],
                                 [1,  -4, 1],
                                 [ 0, 1,  0]], dtype=np.float32)

    original_image = load_image(image_path)
    if original_image is None:
        return

    # Отображение исходного изображения
    display_image(original_image, "Original")

    # Применение фильтра Лапласа
    laplacian_response = apply_laplacian_filter(original_image, laplacian_kernel)
    display_image(laplacian_response, "Laplacian Response")

    # Коррекция резкости исходного изображения
    k = 0.25
    sharpened_image = sharpen_image(original_image, laplacian_response, k)
    display_image(sharpened_image, f"Sharpened Image, k={k}")

    # Построение профилей для заданного номера строки
    plot_profiles(original_image, sharpened_image, profile_row)

if __name__ == "__main__":
    main()
