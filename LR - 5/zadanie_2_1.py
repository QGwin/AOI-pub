import cv2
import matplotlib.pyplot as plt

image = cv2.imread('letters.jpg', cv2.IMREAD_GRAYSCALE)

x, y, w, h = 13, 101, 30, 33

# Вырезаем шаблон для символа O
template = image[y:y+h, x:x+w]

# Сохраняем шаблон
cv2.imwrite('letter.jpg', template)

# Визуализация исходного изображения и шаблона
plt.subplot(1, 2, 1)
plt.imshow(image, cmap='gray')
plt.title('Исходное изображение')

plt.subplot(1, 2, 2)
plt.imshow(template, cmap='gray')
plt.title('Шаблон символа')

plt.show()
