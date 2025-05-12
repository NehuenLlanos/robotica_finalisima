import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Parámetros conocidos
KNOWN_DISTANCE = 15.0  # en cm
KNOWN_DIAMETER = 4   # en cm

# image = cv2.imread("calibracion.jpeg")

# Construir la ruta relativa para acceder a la imagen desde PRACTICA
image_path = os.path.join(os.getcwd(), '..', 'Imagenes', 'calibracion.jpeg')

# Convertir la ruta relativa a una ruta absoluta
image_path = os.path.abspath(image_path)

# Leer la imagen
image = cv2.imread(image_path)

hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Rango para azul oscuro (ajustable)
lower_blue = np.array([100, 100, 40])
upper_blue = np.array([130, 255, 255])
mask = cv2.inRange(hsv, lower_blue, upper_blue)

contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

if contours:
    c = max(contours, key=cv2.contourArea)
    ((x, y), radius) = cv2.minEnclosingCircle(c)
    
    if radius > 1:
        focal_length = (2 * radius * KNOWN_DISTANCE) / KNOWN_DIAMETER
        print(f"Radio en píxeles: {radius:.2f}")
        print(f"Longitud focal estimada: {focal_length:.2f} px")
        
        output = image.copy()
        cv2.circle(output, (int(x), int(y)), int(radius), (0, 255, 0), 2)
        cv2.putText(output, f"f={focal_length:.2f}px", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        output_path = os.path.join(os.path.dirname(image_path), 'calibracion_exitosa.jpeg')
        cv2.imwrite(output_path, output)

        print(f"Imagen guardada como: {output_path}")

        output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        plt.imshow(output_rgb)
        plt.axis("off")
        plt.title("Círculo detectado")
        plt.show()
    else:
        print("Radio demasiado pequeño. ¿Está bien iluminado el objeto?")
else:
    print("No se detectó ningún objeto azul.")
