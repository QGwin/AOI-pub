import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from scipy.ndimage import rotate

def load_and_preprocess_image(image_path):
    image = Image.open(image_path)
    gray_image = ImageOps.grayscale(image)
    return np.array(gray_image)

def rotate_image(image, angle):
    rotated_image = rotate(image, angle, reshape=False, order=0)
    return rotated_image

def compute_residual(original_image, transformed_image):
    height, width = original_image.shape
    transformed_cropped = transformed_image[:height, :width]
    
    # Вычисляем матрицу невязки
    residual = original_image - transformed_cropped
    return residual

def compute_statistics(residual):
    # Вычисляем среднеквадратичное отклонение и максимум модуля невязки
    mse = np.mean(residual**2)
    max_residual = np.max(np.abs(residual))
    return mse, max_residual

def visualize_results(original_image, transformed_image, residual):
    plt.figure(figsize=(15, 10))

    plt.subplot(1, 3, 1)
    plt.imshow(original_image, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.imshow(transformed_image, cmap='gray')
    plt.title('Transformed Image')
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.imshow(residual, cmap='gray')
    plt.title('Residual')
    plt.axis('off')

    plt.show()

def main():
    theta = -35
    image_path = 'foto_4_10.jpg'

    # Загружаем и обрабатываем изображение
    original_image = load_and_preprocess_image(image_path)
    
    # Поворачиваем изображение
    transformed_image = rotate_image(original_image, theta)

    # Вычисляем невязку
    residual = compute_residual(original_image, transformed_image)

    mse, max_residual = compute_statistics(residual)
    print(f'Среднеквадратичное отклонение: {mse}')
    print(f'Максимальный модуль невязки: {max_residual}')

    # Визуализируем результаты
    visualize_results(original_image, transformed_image, residual)

if __name__ == '__main__':
    main()
