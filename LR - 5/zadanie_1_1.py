import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate

# Векторы
f = np.array([0, 0, 1, 2, 3, 0, 0, 0])
w = np.array([0, 1, 3, 2])

# Вычисление кросс-корреляции
corr = correlate(f, w, mode='full')

# Построение графика
plt.figure(figsize=(10, 5))

plt.subplot(2, 1, 1)
plt.stem(f, basefmt=" ")
plt.title('Вектор f')

plt.subplot(2, 1, 2)
plt.stem(corr, basefmt=" ") 
plt.title('Кросс-корреляция f и w')

plt.tight_layout()
plt.show()
