import numpy as np
import matplotlib.pyplot as plt

def create_affine_transformations():
    # Масштабирование
    scale_x = 0.75
    scale_y = 1.2
    S = np.array([[scale_x, 0, 0],
                  [0, scale_y, 0],
                  [0, 0, 1]])

    # Перенос
    translate_x = 15
    translate_y = 15
    T = np.array([[1, 0, translate_x],
                  [0, 1, translate_y],
                  [0, 0, 1]])

    # Поворот
    theta = -25
    theta_rad = np.radians(theta)
    R = np.array([[np.cos(theta_rad), -np.sin(theta_rad), 0],
                  [np.sin(theta_rad), np.cos(theta_rad), 0],
                  [0, 0, 1]])

    return S, T, R

def create_test_grid():
    x = np.linspace(-50, 50, 10)
    y = np.linspace(-50, 50, 10)
    grid_x, grid_y = np.meshgrid(x, y)
    points = np.vstack([grid_x.ravel(), grid_y.ravel(), np.ones(grid_x.size)]).T
    return points

def visualize_transformations(original_points, transformations, show_center_of_rotation=False):
    center_of_rotation = np.array([0, 0, 1])

    for i, (name, transform) in enumerate(transformations):
        transformed_points = original_points @ transform.T
        
        plt.figure(i + 1)
        plt.scatter(original_points[:, 0], original_points[:, 1], color='blue', label='Original')
        plt.scatter(transformed_points[:, 0], transformed_points[:, 1], color='red', label='Transformed')
        
        if show_center_of_rotation and name == 'Rotation':
            rotated_center = transform @ center_of_rotation
            plt.scatter(rotated_center[0], rotated_center[1], color='green', marker='x', s=100, label='Center of Rotation')

        plt.title(f'{name} Transformation' + (' with Rotation Center' if show_center_of_rotation else ''))
        plt.axhline(0, color='black', lw=0.5, ls='--')
        plt.axvline(0, color='black', lw=0.5, ls='--')
        plt.grid()
        plt.legend()
        plt.axis('equal')

    plt.show()

# Основная функция
def main():
    S, T, R = create_affine_transformations()
    
    transformations = [
        ('Scaling', S),
        ('Translation', T),
        ('Rotation', R)
    ]

    original_points = create_test_grid()
    
    visualize_transformations(original_points, transformations, show_center_of_rotation=False)
    
    visualize_transformations(original_points, transformations, show_center_of_rotation=True)

if __name__ == '__main__':
    main()
