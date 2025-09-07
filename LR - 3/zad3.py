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

# Функция для построения маски фильтра нужного направления
def create_line_filter(angle=45):
    if angle == 45:
        line_filter = np.array([[ 2, -1, -1],
                                [-1,  2, -1],
                                [-1, -1,  2]])
    else:
        raise ValueError("Поддерживаются только фильтры для угла -45 градусов.")
    return line_filter

# Основная программа
def main():
    image_path = "Test_line_1.bmp"
    profile_row = 52
    threshold_value = 45

    image = load_and_convert_image(image_path)
    if image is None:
        return

    # Оригинальное изображение
    display_image(image, "Test line")

    # Создание маски фильтра для обнаружения линий под углом 45 градусов
    line_filter = create_line_filter(angle=45)

    # Применение фильтра
    filtered_image = cv2.filter2D(image, -1, line_filter)
    abs_response = np.abs(filtered_image)

    # Отображение изображения модуля отклика
    display_image(abs_response, "Abs otklic")
    cv2.imwrite("abs_otklic.png", abs_response)

    # Построение профиля строки изображения модуля отклика
    profile = abs_response[profile_row, :]
    plt.figure(figsize=(10, 5))
    plt.plot(profile)
    plt.title(f"Profile {profile_row}")
    plt.xlabel("Pixel Index")
    plt.ylabel("Response Magnitude")
    plt.grid(True)
    plt.show()

    # Установка порога отсечения и получение бинарного изображения
    _, threshold_image = cv2.threshold(abs_response, threshold_value, 255, cv2.THRESH_BINARY)

    # Отображение результата после применения порогового отсечения
    display_image(threshold_image, f"Result T={threshold_value}")
    cv2.imwrite(f"result_T_{threshold_value}.png", threshold_image)

if __name__ == "__main__":
    main()
