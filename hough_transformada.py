import numpy as np
import matplotlib.pyplot as plt

def crear_imagen_ejemplo():
    """Crea una imagen de 10x10 con una línea diagonal"""
    img = np.zeros((10, 10))
    # Dibujamos una línea diagonal
    for i in range(10):
        img[i, i] = 1
    return img

def ejemplo_1_horizontal():
    """Línea horizontal en el centro"""
    img = np.zeros((100, 100))
    img[50, :] = 1  # Línea horizontal en fila 50
    return img

def ejemplo_2_vertical():
    """Línea vertical en el centro"""
    img = np.zeros((100, 100))
    img[:, 50] = 1  # Línea vertical en columna 50
    return img

def ejemplo_3_diagonal_inversa():
    """Línea diagonal de derecha a izquierda"""
    img = np.zeros((100, 100))
    for i in range(100):
        img[i, 99-i] = 1  # Diagonal inversa
    return img

def ejemplo_4_diagonal_inclinada():
    """Línea diagonal con pendiente suave"""
    img = np.zeros((100, 100))
    # Línea con pendiente aproximada de 0.5
    for x in range(100):
        y = int(0.5 * x + 25)
        if 0 <= y < 100:
            img[y, x] = 1
    return img

def ejemplo_5_multiples_lineas():
    """Dos líneas que se cruzan formando una X"""
    img = np.zeros((100, 100))
    # Diagonal principal
    for i in range(100):
        img[i, i] = 1
    # Diagonal inversa
    for i in range(100):
        img[i, 99-i] = 1
    return img

def transformada_hough(img, num_thetas=180):
    """
    Aplica la Transformada de Hough para detectar líneas rectas
    
    Parámetros:
    - img: imagen binaria (numpy array)
    - num_thetas: número de ángulos a probar
    
    Retorna:
    - acumulador: espacio de Hough
    - thetas: ángulos utilizados
    - rhos: distancias utilizadas
    """
    altura, ancho = img.shape
    diag = int(np.ceil(np.sqrt(altura**2 + ancho**2)))
    
    # Definir rango de ángulos (0 a 180 grados)
    thetas = np.deg2rad(np.linspace(0, 180, num_thetas))
    
    # Definir rango de distancias (-diag a +diag)
    rhos = np.linspace(-diag, diag, 2 * diag)
    
    # Inicializar acumulador
    acumulador = np.zeros((len(rhos), len(thetas)))
    
    # Obtener coordenadas de píxeles activos (bordes)
    y_coords, x_coords = np.nonzero(img)
    
    # Votar en el espacio de Hough
    for i in range(len(x_coords)):
        x = x_coords[i]
        y = y_coords[i]
        
        for j, theta in enumerate(thetas):
            # Ecuación de la línea en coordenadas polares: rho = x*cos(theta) + y*sin(theta)
            rho = x * np.cos(theta) + y * np.sin(theta)
            
            # Encontrar el índice más cercano de rho
            rho_idx = np.argmin(np.abs(rhos - rho))
            
            # Incrementar el acumulador
            acumulador[rho_idx, j] += 1
    
    return acumulador, thetas, rhos

def encontrar_lineas(acumulador, thetas, rhos, umbral=0.5):
    """
    Encuentra las líneas más prominentes en el espacio de Hough
    
    Parámetros:
    - acumulador: espacio de Hough
    - thetas: ángulos
    - rhos: distancias
    - umbral: porcentaje del máximo para considerar una línea (0-1)
    
    Retorna:
    - lineas: lista de tuplas (rho, theta) de las líneas detectadas
    """
    max_votos = np.max(acumulador)
    lineas = []
    
    # Encontrar picos en el acumulador
    indices = np.argwhere(acumulador >= umbral * max_votos)
    
    for rho_idx, theta_idx in indices:
        rho = rhos[rho_idx]
        theta = thetas[theta_idx]
        votos = acumulador[rho_idx, theta_idx]
        lineas.append((rho, theta, votos))
    
    return lineas

def visualizar_resultados(img, acumulador, thetas, rhos, lineas):
    """Visualiza la imagen original, el espacio de Hough y las líneas detectadas"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Imagen original
    axes[0].imshow(img, cmap='gray')
    axes[0].set_title('Imagen Original (100x100)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('x')
    axes[0].set_ylabel('y')
    axes[0].grid(True, alpha=0.2)
    
    # Espacio de Hough
    axes[1].imshow(acumulador, cmap='hot', aspect='auto',
                   extent=[np.rad2deg(thetas[0]), np.rad2deg(thetas[-1]), 
                          rhos[-1], rhos[0]])
    axes[1].set_title('Espacio de Hough', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Theta (grados)')
    axes[1].set_ylabel('Rho (píxeles)')
    
    # Marcar líneas detectadas en el espacio de Hough
    for rho, theta, votos in lineas:
        axes[1].plot(np.rad2deg(theta), rho, 'cx', markersize=12, markeredgewidth=3)
    
    # Imagen con líneas detectadas
    axes[2].imshow(img, cmap='gray')
    axes[2].set_title(f'Líneas Detectadas ({len(lineas)} líneas)', fontsize=12, fontweight='bold')
    axes[2].set_xlabel('x')
    axes[2].set_ylabel('y')
    
    # Dibujar las líneas detectadas
    for rho, theta, votos in lineas:
        # Convertir de coordenadas polares a cartesianas
        a = np.cos(theta)
        b = np.sin(theta)
        x0 = a * rho
        y0 = b * rho
        
        # Puntos de la línea extendida
        x1 = int(x0 + 1000 * (-b))
        y1 = int(y0 + 1000 * (a))
        x2 = int(x0 - 1000 * (-b))
        y2 = int(y0 - 1000 * (a))
        
        axes[2].plot([x1, x2], [y1, y2], 'r-', linewidth=2.5, alpha=0.8)
        axes[2].set_xlim(0, img.shape[1])
        axes[2].set_ylim(img.shape[0], 0)
    
    axes[2].grid(True, alpha=0.2)
    
    plt.tight_layout()
    plt.show()
    
    # Imprimir resultados
    print("\n=== RESULTADOS DE LA TRANSFORMADA DE HOUGH ===")
    print(f"Líneas detectadas: {len(lineas)}")
    for i, (rho, theta, votos) in enumerate(lineas, 1):
        print(f"\nLínea {i}:")
        print(f"  Rho: {rho:.2f} píxeles")
        print(f"  Theta: {np.rad2deg(theta):.2f} grados")
        print(f"  Votos: {int(votos)}")

# Programa principal
if __name__ == "__main__":
    # Definir todos los ejemplos
    ejemplos = [
        ("Ejemplo 1: Línea Horizontal", ejemplo_1_horizontal()),
        ("Ejemplo 2: Línea Vertical", ejemplo_2_vertical()),
        ("Ejemplo 3: Diagonal Inversa", ejemplo_3_diagonal_inversa()),
        ("Ejemplo 4: Diagonal Inclinada", ejemplo_4_diagonal_inclinada()),
        ("Ejemplo 5: Múltiples Líneas (X)", ejemplo_5_multiples_lineas())
    ]
    
    print("=" * 60)
    print("TRANSFORMADA DE HOUGH - DETECCIÓN DE LÍNEAS")
    print("Imágenes de 100x100 píxeles")
    print("=" * 60)
    
    # Procesar cada ejemplo
    for nombre, imagen in ejemplos:
        print(f"\n{'=' * 60}")
        print(f"{nombre}")
        print(f"{'=' * 60}")
        
        print(f"\nImagen de entrada: {imagen.shape[0]}x{imagen.shape[1]} píxeles")
        print(f"Píxeles activos: {int(np.sum(imagen))}")
        
        # Aplicar Transformada de Hough
        print("\nAplicando Transformada de Hough...")
        acumulador, thetas, rhos = transformada_hough(imagen, num_thetas=180)
        
        # Encontrar líneas (umbral 0.7 = 70% del máximo de votos)
        lineas = encontrar_lineas(acumulador, thetas, rhos, umbral=0.7)
        
        # Visualizar resultados
        visualizar_resultados(imagen, acumulador, thetas, rhos, lineas)
        
        input("\nPresiona Enter para ver el siguiente ejemplo...")
