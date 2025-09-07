import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

def create_affine_transformations(scale_x, scale_y, translate_x, translate_y, theta, center):
    # Масштабирование
    S = np.array([[scale_x, 0, 0],
                  [0, scale_y, 0],
                  [0, 0, 1]])

    # Перенос
    T = np.array([[1, 0, translate_x],
                  [0, 1, translate_y],
                  [0, 0, 1]])

    # Поворот
    theta_rad = np.radians(theta)
    R = np.array([[np.cos(theta_rad), -np.sin(theta_rad), 0],
                  [np.sin(theta_rad), np.cos(theta_rad), 0],
                  [0, 0, 1]])

    # Поворот вокруг центра
    T_center_to_origin = np.array([[1, 0, -center[0]],
                                   [0, 1, -center[1]],
                                   [0, 0, 1]])
    
    T_center_back = np.array([[1, 0, center[0]],
                              [0, 1, center[1]],
                              [0, 1, 1]])

    # Полная матрица преобразования
    transformation_matrix = T_center_back @ R @ T_center_to_origin @ S

    return transformation_matrix

def apply_transformation(image, transformation_matrix):
    width, height = image.size
    
    transformed_image = Image.new('L', (width, height))

    # Применяем преобразование к каждому пикселю
    for y in range(height):
        for x in range(width):
            original_point = np.array([x, y, 1])
            transformed_point = transformation_matrix @ original_point
            
            new_x, new_y = int(transformed_point[0]), int(transformed_point[1])
            
            if 0 <= new_x < width and 0 <= new_y < height:
                transformed_image.putpixel((new_x, new_y), image.getpixel((x, y)))
    
    return transformed_image

def visualize_images(original_image, transformed_image, center):
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.imshow(original_image, cmap='gray')
    plt.scatter(center[0], center[1], color='green', marker='x', s=100, label='Center of Rotation')
    plt.title('Original Image')
    plt.axis('off')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.imshow(transformed_image, cmap='gray')
    plt.scatter(center[0], center[1], color='green', marker='x', s=100, label='Center of Rotation')
    plt.title('Transformed Image')
    plt.axis('off')
    plt.legend()

    plt.show()

def main():
    scale_x = 0.75
    scale_y = 1.0
    translate_x = 50
    translate_y = 50
    theta = 60
    center_of_rotation = np.array([410, 230])

    # Загружаем изображение и преобразуем его в оттенки серого
    original_image = Image.open('foto_4_1.jpg')
    original_image = ImageOps.grayscale(original_image)

    # Создаем аффинную матрицу преобразования
    transformation_matrix = create_affine_transformations(scale_x, scale_y, translate_x, translate_y, theta, center_of_rotation)
    
    # Применяем преобразование
    transformed_image = apply_transformation(original_image, transformation_matrix)

    # Визуализируем
    visualize_images(original_image, transformed_image, center_of_rotation)

if __name__ == '__main__':
    main()
