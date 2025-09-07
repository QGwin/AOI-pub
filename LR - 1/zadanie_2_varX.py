import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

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
                              [0, 0, 1]])

    # Полная матрица преобразования
    transformation_matrix = T_center_back @ R @ T_center_to_origin @ S

    return transformation_matrix

def create_test_grid():
    x = np.linspace(-50, 50, 10)
    y = np.linspace(-50, 50, 10)
    grid_x, grid_y = np.meshgrid(x, y)
    points = np.vstack([grid_x.ravel(), grid_y.ravel(), np.ones(grid_x.size)]).T
    return points

def visualize_transformations(original_points, transformed_points, center):
    plt.figure()
    plt.scatter(original_points[:, 0], original_points[:, 1], color='blue', label='Original')
    plt.scatter(transformed_points[:, 0], transformed_points[:, 1], color='red', label='Transformed')
    plt.scatter(center[0], center[1], color='green', marker='x', s=100, label='Center of Rotation')
    plt.title('Affine Transformation with Center of Rotation')
    plt.axhline(0, color='black', lw=0.5, ls='--')
    plt.axvline(0, color='black', lw=0.5, ls='--')
    plt.grid()
    plt.legend()
    plt.axis('equal')
    plt.show()

def main():
    scale_x = 1.2
    scale_y = 1.5
    translate_x = 30
    translate_y = 30
    theta = 30
    center_of_rotation = np.array([0, 0])

    original_points = create_test_grid()
    
    transformation_matrix = create_affine_transformations(scale_x, scale_y, translate_x, translate_y, theta, center_of_rotation)
    
    transformed_points = original_points @ transformation_matrix.T
    
    visualize_transformations(original_points, transformed_points, center_of_rotation)

if __name__ == '__main__':
    main()
