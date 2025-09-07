import cv2
import numpy as np
import matplotlib.pyplot as plt

# Функция для добавления шума к изображению
def add_noise(image, noise_type, amount=0.075):
    if noise_type == "gaussian":
        row, col = image.shape
        mean = 0
        sigma = 0.1
        gauss = np.random.normal(mean, sigma, (row, col))
        noisy_image = image + gauss
        noisy_image = np.clip(noisy_image, 0, 1)
    elif noise_type == "salt_pepper":
        row, col = image.shape
        s_vs_p = 0.5
        out = np.copy(image)
        # добавление соли
        num_salt = np.ceil(amount * image.size * s_vs_p)
        coords = [np.random.randint(0, i - 1, int(num_salt)) for i in image.shape]
        out[tuple(coords)] = 1

        # добавление перца
        num_pepper = np.ceil(amount * image.size * (1.0 - s_vs_p))
        coords = [np.random.randint(0, i - 1, int(num_pepper)) for i in image.shape]
        out[tuple(coords)] = 0
        noisy_image = out
    elif noise_type == "multiplicative":
        row, col = image.shape
        gauss = np.random.normal(0, 1, (row, col))
        noisy_image = image + image * gauss * amount
        noisy_image = np.clip(noisy_image, 0, 1)
    else:
        noisy_image = image
    return noisy_image

# Загрузка изображения и конвертация в полутоновое
def load_and_convert_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print("Ошибка загрузки изображения!")
        return None
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image / 255.0

# Вывод изображений
def display_image(image, title="Image"):
    plt.imshow(image, cmap='gray')
    plt.title(title)
    plt.axis('off')
    plt.show()

# Основная программа
def main():
    image_path1 = "foto_6_1.tif"
    image_path2 = "foto_6_0.tif"

    for image_path in [image_path1, image_path2]:
        image = load_and_convert_image(image_path)
        if image is None:
            continue

        # Оригинальное изображение
        display_image(image, "Original")

        # Добавление и вывод гауссовского шума
        gaussian_noise_image = add_noise(image, "gaussian")
        display_image(gaussian_noise_image, "Original + Gaussian Noise")

        # Добавление и вывод импульсного шума
        salt_pepper_noise_image = add_noise(image, "salt_pepper", amount=0.1)
        display_image(salt_pepper_noise_image, "Original + Impulse Noise")

        # Добавление и вывод мультипликативного шума
        multiplicative_noise_image = add_noise(image, "multiplicative", amount=0.1)
        display_image(multiplicative_noise_image, "Original + Multiplicative Noise")

if __name__ == "__main__":
    main()
