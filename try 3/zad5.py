import cv2
import numpy as np
import matplotlib.pyplot as plt

# Функция для загрузки изображения и преобразования в полутоновое
def load_and_convert_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print("Ошибка загрузки изображения!")
        return None
    if len(image.shape) == 3:  # Если изображение цветное
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image

# Функция для отображения изображения с пояснением
def display_image(image, title="Image"):
    plt.imshow(image, cmap='gray')
    plt.title(title)
    plt.axis('off')
    plt.show()

# Функция для вычисления градиента по алгоритму Робертса
def compute_roberts(image):
    roberts_x = np.array([[1, 0], [0, -1]], dtype=np.float32)
    roberts_y = np.array([[0, 1], [-1, 0]], dtype=np.float32)
    grad_x = cv2.filter2D(image, -1, roberts_x)
    grad_y = cv2.filter2D(image, -1, roberts_y)
    return np.sqrt(grad_x**2 + grad_y**2)

# Функция для вычисления градиента по алгоритму Собеля
def compute_sobel(image):
    grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    return np.sqrt(grad_x**2 + grad_y**2)

# Функция для вычисления градиента по алгоритму Прюитта
def compute_prewitt(image):
    prewitt_x = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float32)
    prewitt_y = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=np.float32)
    grad_x = cv2.filter2D(image, -1, prewitt_x)
    grad_y = cv2.filter2D(image, -1, prewitt_y)
    return np.sqrt(grad_x**2 + grad_y**2)

# Функция для вычисления градиента с помощью Лапласиана Гаусса
def compute_log(image):
    blurred_img = cv2.GaussianBlur(image, (5, 5), 0)
    log = cv2.Laplacian(blurred_img, cv2.CV_64F)
    return np.abs(log)

# Функция для выделения границ с помощью алгоритма Кэнни
def compute_canny(image, threshold1, threshold2):
    return cv2.Canny(image, threshold1, threshold2)

# Основная программа
def main():
    image_path = "Shuhovskaja.jpg"
    image = load_and_convert_image(image_path)
    if image is None:
        return

    # Оригинальное изображение
    display_image(image, "Original")

    # Выделение границ с помощью алгоритма Робертса
    roberts_edges = compute_roberts(image)
    display_image(roberts_edges, f"Roberts, порог = {threshold1}")
    cv2.imwrite("roberts_edges.png", (roberts_edges * 255).astype(np.uint8))

    # Выделение границ с помощью алгоритма Собеля
    sobel_edges = compute_sobel(image)
    display_image(sobel_edges, "Sobel, порог = авто")
    cv2.imwrite("sobel_edges.png", (sobel_edges * 255).astype(np.uint8))

    # Выделение границ с помощью алгоритма Прюитта
    prewitt_edges = compute_prewitt(image)
    display_image(prewitt_edges, "Prewitt, порог = авто")
    cv2.imwrite("prewitt_edges.png", (prewitt_edges * 255).astype(np.uint8))

    # Выделение границ с помощью алгоритма Лапласиана Гаусса
    log_edges = compute_log(image)
    display_image(log_edges, "LoG (Laplacian of Gaussian), порог = авто")
    cv2.imwrite("log_edges.png", (log_edges * 255).astype(np.uint8))

    # Выделение границ с помощью алгоритма Кэнни
    threshold1 = 50
    threshold2 = 150
    canny_edges = compute_canny(image, threshold1, threshold2)
    display_image(canny_edges, f"Canny, порог = [{threshold1}, {threshold2}]")
    cv2.imwrite(f"canny_edges_{threshold1}_{threshold2}.png", canny_edges)

    # Интерактивный режим для подбора параметров Кэнни
    while True:
        print(f"Текущие пороги: threshold1 = {threshold1}, threshold2 = {threshold2}")
        print("Введите новые значения порогов или 'exit' для выхода.")
        user_input = input("Новые пороги (threshold1 threshold2): ").strip()

        if user_input.lower() == 'exit':
            break

        try:
            threshold1, threshold2 = map(int, user_input.split())
            canny_edges = compute_canny(image, threshold1, threshold2)
            display_image(canny_edges, f"Canny, порог = [{threshold1}, {threshold2}]")
            cv2.imwrite(f"canny_edges_{threshold1}_{threshold2}.png", canny_edges)
        except:
            print("Неверный ввод, попробуйте снова.")

if __name__ == "__main__":
    main()
