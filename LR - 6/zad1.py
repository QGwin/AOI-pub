import cv2
import numpy as np

# Функция для создания изображения с объектами
def create_test_image(test_number):
    # Размеры изображения
    if test_number < 4:
        size = (12, 10)  # Квадрат 12x12 для первых трех тестов
    else:
        size = (150, 150) 

    image = np.zeros(size, np.uint8)

    if test_number == 1:
        objects = [(1, 0), (1, 4), (1, 8), (8, 0), (8, 4)]
        for obj in objects:
            cv2.rectangle(image, obj, (obj[0]+2, obj[1]+2), 255, -1)
    
    elif test_number == 2:
        objects = [(1, 1), (1, 5), (1, 9), (8, 4)]
        for obj in objects:
            cv2.circle(image, obj, 1, 255, -1)
    
    elif test_number == 3:
        
        # Первый объект: маленький прямоугольник с дыркой
        cv2.rectangle(image, (2, 2), (6, 6), 255, -1) 
        cv2.rectangle(image, (3, 3), (5, 5), 0, -1)
        
        # Второй объект: маленький круг с дыркой
        cv2.circle(image, (9, 9), 3, 255, -1) 
        cv2.circle(image, (9, 9), 1, 0, -1) 
    
    elif test_number == 4:
        n4_objects = [(10, 10), (30, 10), (10, 30), (30, 30), (50, 10), (10, 50), (30, 50), (50, 30)]
        for obj in n4_objects:
            cv2.rectangle(image, obj, (obj[0] + 10, obj[1] + 10), 255, -1)

        n8_objects = [(80, 20), (100, 20), (80, 60), (100, 60)]
        for obj in n8_objects:
            cv2.circle(image, obj, 8, 255, -1)

        # Первый объект с дыркой
        cv2.rectangle(image, (50, 80), (70, 100), 255, -1)
        cv2.circle(image, (60, 90), 5, 0, -1) 
        


    return image

# Сохранение изображений в файлы
for i in range(1, 5):
    img = create_test_image(i)
    cv2.imwrite(f"Test_{i}.png", img)

# Функция для подсчета объектов на изображении
def count_objects(image_path):
    # Загрузка изображения
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    # Применение пороговой обработки для выделения объектов
    _, thresh = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
    
    # Поиск контуров объектов
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Количество объектов
    num_objects = len(contours)
    
    return num_objects

# Подсчет объектов для каждого изображения
for i in range(1, 5):
    num_objects = count_objects(f"Test_{i}.png")
    print(f"Количество объектов на Test_{i}: {num_objects}")
