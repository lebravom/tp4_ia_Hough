import numpy as np
import cv2
import matplotlib.pyplot as plt
import sys

def ejemplo_1_circulo_centro():
    """Círculo en el centro de la imagen"""
    img = np.zeros((100, 100), dtype=np.uint8)
    centro = (50, 50)
    radio = 20
    cv2.circle(img, centro, radio, 255, 1)
    return img

def ejemplo_2_circulo_esquina():
    """Círculo en la esquina superior izquierda"""
    img = np.zeros((100, 100), dtype=np.uint8)
    centro = (25, 25)
    radio = 20
    cv2.circle(img, centro, radio, 255, 1)
    return img

def ejemplo_3_dos_circulos():
    """Dos círculos separados"""
    img = np.zeros((100, 100), dtype=np.uint8)
    radio = 15
    cv2.circle(img, (30, 50), radio, 255, 1)
    cv2.circle(img, (70, 50), radio, 255, 1)
    return img

def ejemplo_4_circulo_grande():
    """Círculo grande centrado"""
    img = np.zeros((100, 100), dtype=np.uint8)
    centro = (50, 50)
    radio = 35
    cv2.circle(img, centro, radio, 255, 1)
    return img

def ejemplo_5_multiples_circulos():
    """Tres círculos en triángulo"""
    img = np.zeros((100, 100), dtype=np.uint8)
    radio = 12
    centros = [(50, 25), (30, 65), (70, 65)]
    for centro in centros:
        cv2.circle(img, centro, radio, 255, 1)
    return img

def ejemplo_6_circulos_rellenos():
    """Círculos con borde grueso"""
    img = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(img, (30, 30), 15, 255, 2)
    cv2.circle(img, (70, 70), 20, 255, 2)
    return img

def detectar_circulos_opencv(img, radio_min=None, radio_max=None, param1=50, param2=30):
    """
    Detecta círculos usando HoughCircles de OpenCV
    
    Parámetros:
    - img: imagen en escala de grises (numpy array uint8)
    - radio_min: radio mínimo a buscar (None = automático)
    - radio_max: radio máximo a buscar (None = automático)
    - param1: umbral para detección de bordes Canny (mayor = más estricto)
    - param2: umbral del acumulador (menor = más círculos detectados)
    
    Retorna:
    - circulos: array con círculos detectados [x, y, radio]
    """
    # Si no se especifican radios, usar valores automáticos
    if radio_min is None:
        radio_min = 5
    if radio_max is None:
        radio_max = min(img.shape) // 2
    
    print(f"Buscando círculos con radio entre {radio_min} y {radio_max} píxeles...")
    print(f"Parámetros: param1={param1}, param2={param2}")
    
    # Aplicar HoughCircles
    circulos = cv2.HoughCircles(
        img,
        cv2.HOUGH_GRADIENT,
        dp=1.6,                    # Resolución del acumulador
        minDist=20,              # Distancia mínima entre centros
        param1=param1,           # Umbral superior para Canny
        param2=param2,           # Umbral del acumulador
        minRadius=radio_min,
        maxRadius=radio_max
    )
    
    return circulos

def visualizar_resultados_opencv(img, circulos, titulo="Detección de Círculos"):
    """Visualiza la imagen original y los círculos detectados con OpenCV"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Imagen original
    axes[0].imshow(img, cmap='gray')
    axes[0].set_title('Imagen Original (100x100)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('x')
    axes[0].set_ylabel('y')
    axes[0].grid(True, alpha=0.2)
    
    # Imagen con círculos detectados
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    
    num_circulos = 0
    if circulos is not None:
        circulos = np.uint16(np.around(circulos))
        num_circulos = len(circulos[0])
        
        for i in circulos[0, :]:
            centro_x, centro_y, radio = i[0], i[1], i[2]
            
            # Dibujar círculo detectado
            cv2.circle(img_color, (centro_x, centro_y), radio, (255, 0, 0), 2)
            
            # Dibujar centro
            cv2.circle(img_color, (centro_x, centro_y), 2, (0, 255, 0), 3)
            
            # Añadir texto con información
            texto = f'({centro_x},{centro_y}) r={radio}'
            cv2.putText(img_color, texto, (centro_x - 30, centro_y - radio - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)
    
    axes[1].imshow(img_color)
    axes[1].set_title(f'{titulo} ({num_circulos} círculos)', 
                     fontsize=12, fontweight='bold')
    axes[1].set_xlabel('x')
    axes[1].set_ylabel('y')
    axes[1].grid(True, alpha=0.2)
    
    plt.tight_layout()
    plt.show()
    
    # Imprimir resultados
    print("\n" + "="*60)
    print("RESULTADOS - DETECCIÓN CON OPENCV HoughCircles")
    print("="*60)
    
    if circulos is not None:
        print(f"Círculos detectados: {len(circulos[0])}")
        for i, circulo in enumerate(circulos[0], 1):
            centro_x, centro_y, radio = circulo
            print(f"\nCírculo {i}:")
            print(f"  Centro: ({centro_x}, {centro_y})")
            print(f"  Radio: {radio} píxeles")
    else:
        print("No se detectaron círculos")
        print("\nSugerencias:")
        print("  - Ajustar radio_min y radio_max")
        print("  - Reducir param2 (ej: 20) para ser menos estricto")
        print("  - Aumentar param1 (ej: 100) si hay ruido")

def obtener_parametros():
    """Obtiene los parámetros desde línea de comando o usuario"""
    radio_min = None
    radio_max = None
    
    if len(sys.argv) > 1:
        try:
            radio_min = int(sys.argv[1])
            if len(sys.argv) > 2:
                radio_max = int(sys.argv[2])
            else:
                radio_max = radio_min + 10
            
            print(f"\n✓ Parámetros desde línea de comando:")
            print(f"  Radio mínimo: {radio_min}")
            print(f"  Radio máximo: {radio_max}")
            return radio_min, radio_max
            
        except ValueError:
            print("⚠ Error: Los radios deben ser números enteros")
    
    print("\n" + "="*60)
    print("DETECCIÓN DE CÍRCULOS CON OPENCV")
    print("="*60)
    print("\nPuede ejecutar el programa con parámetros:")
    print("  python detectar_circulos_opencv.py [radio_min] [radio_max]")
    print("\nEjemplo: python detectar_circulos_opencv.py 15 25")
    print("  - Radios parametrizados por defecto: 5-50 (rango amplio)")
    return 5, 50

# Programa principal
if __name__ == "__main__":
    # Obtener parámetros
    radio_min, radio_max = obtener_parametros()
    
    # Definir todos los ejemplos
    ejemplos = [
        ("Ejemplo 1: Círculo Centro (r=20)", ejemplo_1_circulo_centro()),
        ("Ejemplo 2: Círculo Esquina (r=20)", ejemplo_2_circulo_esquina()),
        ("Ejemplo 3: Dos Círculos (r=15)", ejemplo_3_dos_circulos()),
        ("Ejemplo 4: Círculo Grande (r=35)", ejemplo_4_circulo_grande()),
        ("Ejemplo 5: Múltiples Círculos (r=12)", ejemplo_5_multiples_circulos()),
        ("Ejemplo 6: Círculos con Borde Grueso", ejemplo_6_circulos_rellenos())
    ]
    
    print("\n" + "="*60)
    print("DETECCIÓN DE CÍRCULOS CON OPENCV - HoughCircles")
    print(f"Rango de radios: {radio_min} - {radio_max} píxeles")
    print("Imágenes de 100x100 píxeles")
    print("="*60)
    
    # Procesar cada ejemplo
    for nombre, imagen in ejemplos:
        print(f"\n{'='*60}")
        print(f"{nombre}")
        print(f"{'='*60}")
        
        print(f"\nImagen de entrada: {imagen.shape[0]}x{imagen.shape[1]} píxeles")
        print(f"Píxeles activos: {int(np.sum(imagen > 0))}")
        
        # Detectar círculos con OpenCV
        print(f"\nDetectando círculos con OpenCV HoughCircles...")
        circulos = detectar_circulos_opencv(
            imagen, 
            radio_min=radio_min, 
            radio_max=radio_max,
            param1=50,   # Umbral Canny
            param2=30    # Umbral acumulador
        )
        
        # Visualizar resultados
        visualizar_resultados_opencv(imagen, circulos, nombre)
        

    
