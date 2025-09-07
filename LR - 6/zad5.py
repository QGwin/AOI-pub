import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.ndimage import label

# Функция для предварительной обработки изображения
def preprocess_image(image):
    # Преобразуем изображение в градации серого
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Бинаризация изображения
    _, binary_img = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
    
    return binary_img

# Подсчет объектов с 4-х связной связностью
def count_connected_components_4(binary_img):
    structure_4 = np.array([[0, 1, 0],
                            [1, 1, 1],
                            [0, 1, 0]])  # Структурный элемент для N4 (4-х связные)

    labeled_4, num_objects_4 = label(binary_img, structure=structure_4)

    return labeled_4, num_objects_4

# Подсчет объектов с 8-и связной связностью
def count_connected_components_8(binary_img):
    structure_8 = np.array([[1, 1, 1],
                            [1, 1, 1],
                            [1, 1, 1]])  # Структурный элемент для N8 (8-и связные)

    labeled_8, num_objects_8 = label(binary_img, structure=structure_8)

    return labeled_8, num_objects_8

image = cv2.imread('Test_1.jpg')

# Предварительная обработка изображения
binary_img = preprocess_image(image)

# Подсчет 4-х связных объектов
labeled_4, num_objects_4 = count_connected_components_4(binary_img)
print(f"Количество 4-х связных объектов: {num_objects_4}")

# Визуализация 4-х связных объектов
plt.imshow(labeled_4, cmap='nipy_spectral')
plt.title(f'N4: Обнаруженные объекты: {num_objects_4}')
plt.show()

# Подсчет 8-и связных объектов
labeled_8, num_objects_8 = count_connected_components_8(binary_img)
print(f"Количество 8-и связных объектов: {num_objects_8}")

# Визуализация 8-и связных объектов
plt.imshow(labeled_8, cmap='nipy_spectral')
plt.title(f'N8: Обнаруженные объекты: {num_objects_8}')
plt.show()

