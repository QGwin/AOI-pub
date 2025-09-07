import cv2
import numpy as np
import matplotlib.pyplot as plt

# Функция для добавления шума "соль и перец"
def add_salt_pepper_noise(image, density=0.075):
    row, col = image.shape
    noisy_image = np.copy(image)

    # Добавление "соли"
    num_salt = np.ceil(density * image.size * 0.5)
    salt_coords = [np.random.randint(0, i - 1, int(num_salt)) for i in image.shape]
    noisy_image[tuple(salt_coords)] = 1

    # Добавление "перца"
    num_pepper = np.ceil(density * image.size * 0.5)
    pepper_coords = [np.random.randint(0, i - 1, int(num_pepper)) for i in image.shape]
    noisy_image[tuple(pepper_coords)] = 0

    return noisy_image

# Функция для медианной фильтрации изображения
def apply_median_filter(image, kernel_size):
    return cv2.medianBlur((image * 255).astype(np.uint8), kernel_size) / 255.0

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

# Сохранение изображения в файл
def save_image(image, filename):
    cv2.imwrite(filename, (image * 255).astype(np.uint8))

# Основная программа
def main():
    # Параметры
    image_path = "foto_6_0.tif"
    noise_density = 0.35
    kernel_sizes = [3, 5, 7] 

    # Загрузка и преобразование изображения
    image = load_and_convert_image(image_path)
    if image is None:
        return

    # Оригинальное изображение
    display_image(image, "Original")

    # Добавление "соль и перец" шума
    noisy_image = add_salt_pepper_noise(image, density=noise_density)
    display_image(noisy_image, f"Original + Noise d={noise_density}")
    save_image(noisy_image, "noisy_image.png")

    # Применение медианных фильтров
    for kernel_size in kernel_sizes:
        filtered_image = apply_median_filter(noisy_image, kernel_size)
        display_image(filtered_image, f"Result, median {kernel_size}x{kernel_size}")
        save_image(filtered_image, f"filtered_image_{kernel_size}x{kernel_size}.png")

if __name__ == "__main__":
    main()
