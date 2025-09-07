import numpy as np
import cv2
import matplotlib.pyplot as plt

# Функция для предварительной обработки изображения
def preprocess_image(image):
    # Преобразуем изображение в градации серого
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Бинаризация изображения
    _, binary_img = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
    
    return binary_img

# Алгоритм маркировки связных областей для N4 (четырехсвязных объектов)
def label_connected_components_4(image):
    labels = np.zeros_like(image, dtype=int)
    label = 1
    h, w = image.shape

    # Первый проход
    for i in range(1, h):
        for j in range(1, w):
            if image[i, j] == 255:  # Если это часть объекта
                neighbors = [labels[i-1, j], labels[i, j-1]]  # Соседи сверху и слева
                min_neighbor = min([x for x in neighbors if x > 0], default=0)
                
                if min_neighbor == 0:
                    labels[i, j] = label
                    label += 1
                else:
                    labels[i, j] = min_neighbor
    
    # Вывод результата после первого прохода
    print(f"Результат первого прохода для N4: {np.unique(labels)}")

    # Второй проход (связь между метками)
    for i in range(1, h):
        for j in range(1, w):
            if labels[i, j] > 0:
                neighbors = [labels[i-1, j], labels[i, j-1]]
                min_neighbor = min([x for x in neighbors if x > 0], default=labels[i, j])
                labels[i, j] = min(min_neighbor, labels[i, j])

    unique_labels = set(np.unique(labels)) - {0}
    num_objects = len(unique_labels)

    return labels, num_objects

# Алгоритм маркировки связных областей для N8 (восьмисвязных объектов)
def label_connected_components_8(image):
    labels = np.zeros_like(image, dtype=int)
    label = 1
    h, w = image.shape

    # Первый проход
    for i in range(1, h):
        for j in range(1, w):
            if image[i, j] == 255:
                neighbors = [
                    labels[i-1, j], labels[i, j-1]
                ]
                if i > 0 and j > 0:
                    neighbors.append(labels[i-1, j-1])
                if i > 0 and j < w - 1:
                    neighbors.append(labels[i-1, j+1])

                min_neighbor = min([x for x in neighbors if x > 0], default=0)
                
                if min_neighbor == 0:
                    labels[i, j] = label
                    label += 1
                else:
                    labels[i, j] = min_neighbor

    # Вывод результата после первого прохода
    print(f"Результат первого прохода для N8: {np.unique(labels)}")

    # Второй проход (связь между метками)
    for i in range(1, h):
        for j in range(1, w):
            if labels[i, j] > 0:
                neighbors = [
                    labels[i-1, j], labels[i, j-1]
                ]
                if i > 0 and j > 0:
                    neighbors.append(labels[i-1, j-1])
                if i > 0 and j < w - 1:
                    neighbors.append(labels[i-1, j+1])

                min_neighbor = min([x for x in neighbors if x > 0], default=labels[i, j])
                labels[i, j] = min(min_neighbor, labels[i, j])

    unique_labels = set(np.unique(labels)) - {0}
    num_objects = len(unique_labels)

    return labels, num_objects

image = cv2.imread('Test_1.jpg')

# Предварительная обработка изображения
binary_img = preprocess_image(image)

# Подсчет N4 объектов
labels_4, num_objects_4 = label_connected_components_4(binary_img)
print(f"Количество 4-х связных объектов: {num_objects_4}")

# Визуализация результатов N4
plt.imshow(labels_4, cmap='nipy_spectral')
plt.title(f'N4: Обнаруженные объекты: {num_objects_4}')
plt.show()

# Подсчет N8 объектов
labels_8, num_objects_8 = label_connected_components_8(binary_img)
print(f"Количество 8-и связных объектов: {num_objects_8}")

# Визуализация результатов N8
plt.imshow(labels_8, cmap='nipy_spectral')
plt.title(f'N8: Обнаруженные объекты: {num_objects_8}')
plt.show()
