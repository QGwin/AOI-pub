import cv2
import numpy as np
import matplotlib.pyplot as plt

# Функция для регулировки контрастности (уменьшение в 2 раза)
def adjust_contrast(image, factor=0.5):
    return cv2.convertScaleAbs(image, alpha=factor, beta=0)

# Функция для регулировки яркости (увеличение средней яркости)
def adjust_brightness(image, beta_value=50):
    return cv2.convertScaleAbs(image, alpha=1, beta=beta_value)

# 1. Загрузка изображения
image = cv2.imread('Im_5_1.jpg', cv2.IMREAD_GRAYSCALE)

# Сохранение исходного изображения
cv2.imwrite('file_name_4_1.jpg', image)

# 2. Уменьшение контрастности в 2 раза
image_low_contrast = adjust_contrast(image, factor=0.5)
cv2.imwrite('file_name_4_2.jpg', image_low_contrast)

# 3. Увеличение средней яркости
image_high_brightness = adjust_brightness(image, beta_value=50)
cv2.imwrite('file_name_4_3.jpg', image_high_brightness)

# 4. Вырезание небольшого фрагмента (шаблона) из изображения
x, y, w, h = 1, 1, 200, 200
template = image[y:y+h, x:x+w]
cv2.imwrite('T_file_name_4_1.jpg', template)

# 5. Визуализация изображений
plt.figure(figsize=(10, 10))

plt.subplot(2, 2, 1)
plt.imshow(image, cmap='gray')
plt.title('Исходное изображение (file_name_4_1)')

plt.subplot(2, 2, 2)
plt.imshow(image_low_contrast, cmap='gray')
plt.title('Уменьшенная контрастность (file_name_4_2)')

plt.subplot(2, 2, 3)
plt.imshow(image_high_brightness, cmap='gray')
plt.title('Увеличенная яркость (file_name_4_3)')

plt.subplot(2, 2, 4)
plt.imshow(template, cmap='gray')
plt.title('Шаблон (T_file_name_4_1)')

plt.tight_layout()
plt.show()
