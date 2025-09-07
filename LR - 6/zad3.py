import numpy as np
import cv2
import matplotlib.pyplot as plt

def preprocess_image(image):
    # Преобразование изображения в градации серого
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Применение GaussianBlur для сглаживания
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Применение порогового значения для бинаризации
    _, binary_img = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY_INV)
    
    return binary_img

def corner_algorithm(image):
    h, w = image.shape
    labels = np.zeros_like(image, dtype=int)
    label = 1

    def is_corner(i, j):
        """ Функция для проверки угловых соседей """
        if image[i, j] == 255:
            if (image[i-1, j-1] == 0 and image[i-1, j+1] == 0 and 
                image[i+1, j-1] == 0 and image[i+1, j+1] == 0):
                return False
            return True
        return False

    for i in range(1, h-1):
        for j in range(1, w-1):
            if is_corner(i, j):
                if labels[i-1, j] > 0:
                    labels[i, j] = labels[i-1, j]
                elif labels[i, j-1] > 0:
                    labels[i, j] = labels[i, j-1]
                else:
                    labels[i, j] = label
                    label += 1

    for i in range(1, h-1):
        for j in range(1, w-1):
            if labels[i, j] > 0:
                neighbors = [labels[i-1, j], labels[i+1, j], labels[i, j-1], labels[i, j+1]]
                min_neighbor = min([x for x in neighbors if x > 0], default=labels[i, j])
                labels[i, j] = min(min_neighbor, labels[i, j])

    unique_labels = set(np.unique(labels)) - {0}
    num_objects = len(unique_labels)
    return labels, num_objects

image = cv2.imread('Test_1.jpg')

# Предварительная обработка изображения
binary_img = preprocess_image(image)

# Применение уголкового алгоритма
labels, num_objects = corner_algorithm(binary_img)

print(f"Количество объектов: {num_objects}")

# Визуализация результатов
plt.imshow(labels, cmap='nipy_spectral')
plt.title(f'Обнаруженные объекты: {num_objects}')
plt.show()
