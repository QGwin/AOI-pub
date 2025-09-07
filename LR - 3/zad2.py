import cv2
import numpy as np
import matplotlib.pyplot as plt

# Функция для загрузки и преобразования изображения в полутоновое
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

# Основная программа
def main():
    image_path = "test_dot_1.tif"

    image = load_and_convert_image(image_path)
    if image is None:
        return

    # Оригинальное изображение
    display_image(image, "Test dot")

    laplacian_filter = np.array([[1,  1,  1],
                                 [1, -8,  1],
                                 [1,  1,  1]])

    # Применение фильтра
    filtered_image = cv2.filter2D(image, -1, laplacian_filter)
    abs_response = np.abs(filtered_image)

    # Отображение изображения модуля отклика
    display_image(abs_response, "Abs otklic")
    cv2.imwrite("abs_otklic.png", abs_response)

    # Установка порога вручную
    threshold_value = 50
    _, threshold_image = cv2.threshold(abs_response, threshold_value, 255, cv2.THRESH_BINARY)
    
    # Отображение результата после применения порогового отсечения
    display_image(threshold_image, f"Result T={threshold_value}")
    cv2.imwrite(f"result_T_{threshold_value}.png", threshold_image)

if __name__ == "__main__":
    main()
