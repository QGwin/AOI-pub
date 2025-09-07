import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate2d

# Матрица f (6x6) и матрица w (3x3)
f = np.zeros((5, 5))
f[2, 3] = 1

w = np.array([[0, 1, 2],
              [3, 0, 0],
              [0, 0, 0]])

# Вычисление двумерной кросс-корреляции
corr2d = correlate2d(f, w, mode='full')

# Поиск максимального значения корреляции и координат
max_corr_value = np.max(corr2d)
max_corr_coords = np.unravel_index(np.argmax(corr2d), corr2d.shape)

# Визуализация
plt.figure(figsize=(10, 10))

plt.subplot(2, 2, 1)
plt.imshow(f, cmap='gray')
plt.title('Матрица f')

plt.subplot(2, 2, 2)
plt.imshow(w, cmap='gray')
plt.title('Матрица w')

plt.subplot(2, 2, 3)
plt.imshow(corr2d, cmap='gray')
plt.title('Кросс-корреляция')

plt.show()

print(f"Максимальное значение корреляции: {max_corr_value}")
print(f"Координаты максимума: {max_corr_coords}")
