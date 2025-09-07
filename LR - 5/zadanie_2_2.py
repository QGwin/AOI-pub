import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate2d

# Функция для нормализации изображения
def preprocess_image(image):
    # Применим пороговое значение для бинаризации
    _, binary_image = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
    return binary_image

# Функция для выполнения корреляции
def correlate_images(image, template):
    if image is None or template is None:
        raise ValueError("Изображение или шаблон не загружены.")
    
    correlation = correlate2d(image, template, mode='valid')
    return correlation

# Функция для нахождения позиции совпадения и обведения
def draw_rectangle(image, template, correlation):
    y, x = np.unravel_index(np.argmax(correlation), correlation.shape)
    h, w = template.shape
    image_with_rectangle = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(image_with_rectangle, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return image_with_rectangle

image1 = cv2.imread('letters.jpg', cv2.IMREAD_GRAYSCALE)
template = cv2.imread('letter.jpg', cv2.IMREAD_GRAYSCALE)

# Предобработка изображений (нормализация)
image1 = preprocess_image(image1)
template = preprocess_image(template)

# Выполняем кросс-корреляцию
correlation1 = correlate_images(image1, template)
image1_with_rectangle = draw_rectangle(image1, template, correlation1)

# Загрузка второго изображения
image2 = cv2.imread('letter+sinus.jpg', cv2.IMREAD_GRAYSCALE)
image2 = preprocess_image(image2)

# Выполняем кросс-корреляцию для второго изображения
correlation2 = correlate_images(image2, template)
image2_with_rectangle = draw_rectangle(image2, template, correlation2)

# Визуализация результата
plt.subplot(2, 2, 1)
plt.imshow(image1, cmap='gray')
plt.title('Исходное letters.jpg')

plt.subplot(2, 2, 2)
plt.imshow(image1_with_rectangle)
plt.title('Распознанный символ на letters.jpg')

plt.subplot(2, 2, 3)
plt.imshow(image2, cmap='gray')
plt.title('Исходное letters+sinus.jpg')

plt.subplot(2, 2, 4)
plt.imshow(image2_with_rectangle)
plt.title('Распознанный символ на letters+sinus.jpg')

plt.tight_layout()
plt.show()
