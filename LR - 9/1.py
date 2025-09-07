import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.measure import label, regionprops
from skimage.morphology import remove_small_objects, dilation, square


# 1) Загрузка изображения и вывод его в графическое окно с указанием размеров
def load_and_display_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Изображение не найдено или путь указан неверно.")

    # Преобразуем изображение из BGR (OpenCV) в RGB (Matplotlib)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(10, 5))
    plt.imshow(image_rgb)
    plt.title(f"Исходное изображение\nРазмер: {image.shape[1]}x{image.shape[0]}")
    plt.axis('off')
    plt.show()

    return image


# 2) Преобразование цветного изображения в монохромное
def convert_to_monochrome(image):
    if len(image.shape) == 3:
        monochrome_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        monochrome_image = image

    plt.figure(figsize=(10, 5))
    plt.imshow(monochrome_image, cmap='gray')
    plt.title("Монохромное изображение")
    plt.axis('off')
    plt.show()

    return monochrome_image


# 3) Бинаризация изображения с адаптивным порогом
def binarize_image(image):
    # Используем адаптивную бинаризацию для лучшего выделения объектов
    binary_image = cv2.adaptiveThreshold(
        image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )

    # Удаление мелких артефактов
    binary_image = remove_small_objects(binary_image.astype(bool), min_size=50).astype(np.uint8) * 255

    # Морфологическая операция (дилатация) для улучшения связности цифр
    binary_image = dilation(binary_image, square(3))

    plt.figure(figsize=(10, 5))
    plt.imshow(binary_image, cmap='gray')
    plt.title("Бинаризованное изображение")
    plt.axis('off')
    plt.show()

    return binary_image


# 4) Расчет матрицы меток и вывод количества объектов
def calculate_label_matrix(binary_image):
    label_matrix = label(binary_image)
    num_objects = label_matrix.max()

    plt.figure(figsize=(10, 5))
    plt.imshow(label_matrix, cmap='nipy_spectral')
    plt.title(f"Матрица меток\nКоличество объектов: {num_objects}")
    plt.axis('off')
    plt.show()

    return label_matrix, num_objects


# 5) Анализ бинарного изображения и выбор дескрипторов
def analyze_and_select_descriptors(label_matrix):
    regions = regionprops(label_matrix)
    descriptors = []

    for region in regions:
        # Проверка на нулевое значение minor_axis_length
        if region.minor_axis_length == 0:
            aspect_ratio = np.inf  # Бесконечность, если minor_axis_length равно нулю
        else:
            aspect_ratio = region.major_axis_length / region.minor_axis_length

        descriptors.append({
            'area': region.area,
            'centroid': region.centroid,
            'bbox': region.bbox,
            'orientation': region.orientation,
            'aspect_ratio': aspect_ratio
        })

    return descriptors


# 6) Создание образца объекта интереса (цифры)
def create_object_of_interest(descriptors):
    # Фильтрация объектов по площади и соотношению сторон (пример для цифр)
    min_area = 100  # Минимальная площадь объекта
    max_area = 1000  # Максимальная площадь объекта
    min_aspect_ratio = 0.5  # Минимальное соотношение сторон
    max_aspect_ratio = 2.0  # Максимальное соотношение сторон

    return [
        desc for desc in descriptors
        if (min_area <= desc['area'] <= max_area) and
           (min_aspect_ratio <= desc['aspect_ratio'] <= max_aspect_ratio)
    ]


# 7) Вычисление дескрипторов и их анализ
def compute_and_analyze_descriptors(descriptors):
    for desc in descriptors:
        print(f"Дескрипторы объекта: {desc}")


# 8) Поиск и локализация объектов интереса (цифр)
def locate_objects_of_interest(image, descriptors, color=(0, 255, 0)):
    output_image = image.copy()

    for desc in descriptors:
        bbox = desc['bbox']
        cv2.rectangle(output_image, (bbox[1], bbox[0]), (bbox[3], bbox[2]), color, 2)

    plt.figure(figsize=(10, 5))
    plt.imshow(output_image, cmap='gray')
    plt.title("Объекты интереса (цифры) выделены рамкой")
    plt.axis('off')
    plt.show()

    return output_image


# 9) Формирование бинарной маски и выделение объектов на цветном изображении
def create_and_apply_mask(color_image, binary_image):
    mask = binary_image > 0
    output_image = color_image.copy()
    output_image[~mask] = 0

    plt.figure(figsize=(10, 5))
    plt.imshow(output_image)
    plt.title("Объекты интереса (цифры) выделены на цветном изображении")
    plt.axis('off')
    plt.show()

    return output_image


# Основная функция для Задания 4
def main_task4(image_path):
    # 1) Загрузка и вывод изображения
    image = load_and_display_image(image_path)

    # 2) Преобразование в монохромное изображение
    monochrome_image = convert_to_monochrome(image)

    # 3) Бинаризация изображения
    binary_image = binarize_image(monochrome_image)

    # 4) Расчет матрицы меток
    label_matrix, num_objects = calculate_label_matrix(binary_image)

    # 5) Анализ и выбор дескрипторов
    descriptors = analyze_and_select_descriptors(label_matrix)

    # 6) Создание образца объекта интереса (цифры)
    object_of_interest = create_object_of_interest(descriptors)

    # 7) Вычисление и анализ дескрипторов
    compute_and_analyze_descriptors(object_of_interest)

    # 8) Поиск и локализация объектов интереса (цифр)
    located_image = locate_objects_of_interest(monochrome_image, object_of_interest)

    # 9) Формирование бинарной маски и выделение объектов на цветном изображении
    final_image = create_and_apply_mask(image, binary_image)


# Запуск программы для Задания 4
if __name__ == "__main__":
    image_path = "digits_image.jpg"  # Укажите путь к вашему изображению с цифрами
    main_task4(image_path)