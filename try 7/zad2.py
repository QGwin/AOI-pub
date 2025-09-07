import numpy as np
import cv2
import matplotlib.pyplot as plt

# Реализация алгоритма bw_label (аналог маркировки объектов)
def bw_label_1(image, connectivity=4):
    label = 1
    labels = np.zeros_like(image, dtype=int)
    
    for i in range(1, image.shape[0]-1):
        for j in range(1, image.shape[1]-1):
            if image[i, j] == 255:
                if connectivity == 4:
                    neighbors = [labels[i-1, j], labels[i, j-1]]
                elif connectivity == 8:
                    neighbors = [labels[i-1, j], labels[i, j-1], labels[i-1, j-1], labels[i-1, j+1]]
                
                if any(neighbors):
                    labels[i, j] = min([n for n in neighbors if n > 0])
                else:
                    labels[i, j] = label
                    label += 1
    
    label_map = {i: i for i in range(1, label)}
    for i in range(1, image.shape[0]-1):
        for j in range(1, image.shape[1]-1):
            if labels[i, j] > 0:
                if connectivity == 4:
                    neighbors = [labels[i-1, j], labels[i, j-1]]
                elif connectivity == 8:
                    neighbors = [labels[i-1, j], labels[i, j-1], labels[i-1, j-1], labels[i-1, j+1]]
                
                for neighbor in neighbors:
                    if neighbor > 0 and neighbor != labels[i, j]:
                        min_label = min(labels[i, j], neighbor)
                        max_label = max(labels[i, j], neighbor)
                        label_map[max_label] = min_label
    
    # Применение карты меток для окончательного результата
    for i in range(1, image.shape[0]-1):
        for j in range(1, image.shape[1]-1):
            if labels[i, j] > 0:
                labels[i, j] = label_map[labels[i, j]]
    
    num_objects = len(set(label_map.values()))
    return labels, num_objects

test4_img = cv2.imread('Test_4.png', cv2.IMREAD_GRAYSCALE)
_, binary_img = cv2.threshold(test4_img, 127, 255, cv2.THRESH_BINARY)

# Подсчет объектов с 4-й связностью
labels_4, num_objects_4 = bw_label_1(binary_img, connectivity=4)
print(f"Количество 4-х связных объектов: {num_objects_4}")

# Подсчет объектов с 8-й связностью
labels_8, num_objects_8 = bw_label_1(binary_img, connectivity=8)
print(f"Количество 8-и связных объектов: {num_objects_8}")

# Отображение меток после алгоритма
plt.subplot(1, 2, 1)
plt.imshow(labels_4, cmap='nipy_spectral')
plt.title('4-connected labels')

plt.subplot(1, 2, 2)
plt.imshow(labels_8, cmap='nipy_spectral')
plt.title('8-connected labels')

plt.show()


# Использование встроенной функции для подсчета объектов
def count_objects_with_cv2(image, connectivity=4):
    num_labels, labels_im = cv2.connectedComponents(image, connectivity)
    return labels_im, num_labels - 1  # Уменьшаем на 1, чтобы не считать фон

# Подсчет объектов с 4-й связностью с помощью cv2
labels_cv2_4, num_objects_cv2_4 = count_objects_with_cv2(binary_img, connectivity=4)
print(f"Количество 4-х связных объектов (cv2): {num_objects_cv2_4}")

# Подсчет объектов с 8-й связностью с помощью cv2
labels_cv2_8, num_objects_cv2_8 = count_objects_with_cv2(binary_img, connectivity=8)
print(f"Количество 8-и связных объектов (cv2): {num_objects_cv2_8}")

# Отображение меток после использования cv2
plt.subplot(1, 2, 1)
plt.imshow(labels_cv2_4, cmap='nipy_spectral')
plt.title('4-connected labels (cv2)')

plt.subplot(1, 2, 2)
plt.imshow(labels_cv2_8, cmap='nipy_spectral')
plt.title('8-connected labels (cv2)')

plt.show()
