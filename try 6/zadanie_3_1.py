import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate2d

# Функция для выполнения нормированной кросс-корреляции
def norm_cross_correlation(image, template):
    image_mean = np.mean(image)
    template_mean = np.mean(template)
    
    image_centered = image - image_mean
    template_centered = template - template_mean
    
    # Вычисление числителя (сумма произведений)
    numerator = correlate2d(image_centered, template_centered, mode='valid')
    
    # Вычисление знаменателя (нормализация)
    image_squared_sum = np.sum(image_centered**2)
    template_squared_sum = np.sum(template_centered**2)
    denominator = np.sqrt(image_squared_sum * template_squared_sum)
    
    # Нормированная кросс-корреляция
    ncc = numerator / denominator
    return ncc

# Функция для нахождения позиции совпадения и обведения
def draw_rectangle(image, template, correlation):
    y, x = np.unravel_index(np.argmax(correlation), correlation.shape)
    
    h, w = template.shape
    
    # Копируем исходное изображение для отображения результата
    image_with_rectangle = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    
    # Обводим распознанную область на изображении
    cv2.rectangle(image_with_rectangle, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    return image_with_rectangle

image = cv2.imread('letter+sinus.jpg', cv2.IMREAD_GRAYSCALE)
template = cv2.imread('letter.jpg', cv2.IMREAD_GRAYSCALE)  # Убедитесь, что путь к файлу символа верный

# Проверяем, что изображения загружены корректно
if image is None:
    raise FileNotFoundError("Изображение 'letter+sinus.jpg' не найдено.")
if template is None:
    raise FileNotFoundError("Шаблон 'letter.jpg' не найден.")

# Выполняем нормированную кросс-корреляцию
ncc_result = norm_cross_correlation(image, template)

# Обводим распознанный символ на изображении
image_with_rectangle = draw_rectangle(image, template, ncc_result)

# Визуализация результатов
plt.subplot(3, 3, 1)
plt.imshow(image, cmap='gray')
plt.title('letters+sinus.jpg')

plt.subplot(3, 3, 3)
plt.imshow(ncc_result, cmap='gray')
plt.title('кросс-корреляция')

plt.subplot(1, 3, 2)
plt.imshow(image_with_rectangle)
plt.title('распознанный символ')

plt.tight_layout()
plt.show()
