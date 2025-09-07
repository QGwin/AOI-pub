import cv2
import numpy as np
import matplotlib.pyplot as plt

# Функция для загрузки изображения и преобразования в полутоновое
def load_and_convert_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print("Ошибка загрузки изображения!")
        return None
    if len(image.shape) == 3: 
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image

# Функция для отображения изображения с пояснением
def display_image(image, title="Image"):
    plt.imshow(image, cmap='gray')
    plt.title(title)
    plt.axis('off')
    plt.show()

# Функция для вычисления градиента по алгоритму Собеля
def compute_roberts_gradient(image):
    gradient_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)

    gradient_magnitude = np.sqrt(gradient_x**2 + gradient_y**2)
    return gradient_x, gradient_y, gradient_magnitude

# Основная программа
def main():
    image_path = "Shuhovskaja.jpg"
    image = load_and_convert_image(image_path)
    if image is None:
        return

    # Оригинальное изображение
    display_image(image, "Original")

    # Вычисление градиентов по алгоритму Робертса
    gradient_x, gradient_y, gradient_magnitude = compute_roberts_gradient(image)

    # Отображение градиента по оси X
    display_image(gradient_x, "Sobel Gradient X")
    cv2.imwrite("roberts_gradient_x.png", (gradient_x * 255).astype(np.uint8))

    # Отображение градиента по оси Y
    display_image(gradient_y, "Sobel Gradient Y")
    cv2.imwrite("roberts_gradient_y.png", (gradient_y * 255).astype(np.uint8))

    # Отображение модуля градиента
    display_image(gradient_magnitude, "Sobel Gradient Magnitude")
    cv2.imwrite("roberts_gradient_magnitude.png", (gradient_magnitude * 255).astype(np.uint8))

if __name__ == "__main__":
    main()
