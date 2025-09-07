import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate2d

# Функция для нормированной кросс-корреляции
def norm_cross_correlation(image, template):
    image_mean = np.mean(image)
    template_mean = np.mean(template)
    
    image_centered = image - image_mean
    template_centered = template - template_mean
    
    numerator = correlate2d(image_centered, template_centered, mode='valid')
    
    image_squared_sum = np.sum(image_centered**2)
    template_squared_sum = np.sum(template_centered**2)
    denominator = np.sqrt(image_squared_sum * template_squared_sum)
    
    return numerator / denominator

# Функция для нахождения координат максимальной корреляции и обведения прямоугольника
def find_and_draw_rectangle(image, template, ncc_result):
    # Находим координаты максимума
    max_corr_value = np.max(ncc_result)
    max_loc = np.unravel_index(np.argmax(ncc_result), ncc_result.shape)
    
    # Размеры шаблона
    h, w = template.shape
    
    # Координаты углов прямоугольника
    top_left = max_loc
    bottom_right = (top_left[1] + w, top_left[0] + h)
    
    # Копия изображения для рисования
    image_with_rect = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    
    # Рисуем прямоугольник
    cv2.rectangle(image_with_rect, top_left, bottom_right, (0, 0, 0), 2)
    
    return image_with_rect, max_corr_value

# 1. Загрузка изображения сцены и шаблона
scene_image = cv2.imread('file_name_4_1.jpg', cv2.IMREAD_GRAYSCALE)
template_image = cv2.imread('T_file_name_4_1.jpg', cv2.IMREAD_GRAYSCALE)

# Проверка на успешную загрузку
if scene_image is None:
    raise FileNotFoundError("Файл 'file_name_4_1.jpg' не найден.")
if template_image is None:
    raise FileNotFoundError("Файл 'T_file_name_4_1.jpg' не найден.")

# Выполнение корреляции
ncc_result = norm_cross_correlation(scene_image, template_image)

# Поиск максимальной корреляции и обведение прямоугольника
scene_with_rect, max_corr_value_1 = find_and_draw_rectangle(scene_image, template_image, ncc_result)

# 2. Повтор корреляции для уменьшенного контраста и увеличенной яркости
low_contrast_image = cv2.imread('file_name_4_2.jpg', cv2.IMREAD_GRAYSCALE)
high_brightness_image = cv2.imread('file_name_4_3.jpg', cv2.IMREAD_GRAYSCALE)

ncc_result_low_contrast = norm_cross_correlation(low_contrast_image, template_image)
ncc_result_high_brightness = norm_cross_correlation(high_brightness_image, template_image)

# Поиск максимальной корреляции для уменьшенной контрастности и увеличенной яркости
low_contrast_with_rect, max_corr_value_2 = find_and_draw_rectangle(low_contrast_image, template_image, ncc_result_low_contrast)
high_brightness_with_rect, max_corr_value_3 = find_and_draw_rectangle(high_brightness_image, template_image, ncc_result_high_brightness)

# 3. Визуализация результатов
plt.figure(figsize=(10, 15))

plt.subplot(3, 2, 1)
plt.imshow(cv2.cvtColor(scene_with_rect, cv2.COLOR_BGR2RGB))
plt.title(f'Корреляция с исходным изображением\nМаксимум: {max_corr_value_1:.2f}')

plt.subplot(3, 2, 2)
plt.imshow(ncc_result, cmap='gray')
plt.title('Нормированная кросс-корреляция (file_name_4_1)')

plt.subplot(3, 2, 3)
plt.imshow(cv2.cvtColor(low_contrast_with_rect, cv2.COLOR_BGR2RGB))
plt.title(f'Корреляция с уменьшенным контрастом\nМаксимум: {max_corr_value_2:.2f}')

plt.subplot(3, 2, 4)
plt.imshow(ncc_result_low_contrast, cmap='gray')
plt.title('Нормированная кросс-корреляция (file_name_4_2)')

plt.subplot(3, 2, 5)
plt.imshow(cv2.cvtColor(high_brightness_with_rect, cv2.COLOR_BGR2RGB))
plt.title(f'Корреляция с увеличенной яркостью\nМаксимум: {max_corr_value_3:.2f}')

plt.subplot(3, 2, 6)
plt.imshow(ncc_result_high_brightness, cmap='gray')
plt.title('Нормированная кросс-корреляция (file_name_4_3)')

plt.tight_layout()
plt.show()
