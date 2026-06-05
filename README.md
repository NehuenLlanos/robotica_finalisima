# Robótica — Proyecto Final

Sistema de visión por computadora para un robot seguidor de líneas. Procesa video en tiempo real para segmentar el camino, detectar entradas/salidas de escena, clasificar el tipo de trayectoria y determinar la dirección a seguir a partir de flechas indicadoras.

## Funcionalidades

- **Segmentación de video**: separa la línea azul (camino), marcas rojas (flechas/señales) y piso usando el espacio de color HSV
- **Detección de entrada/salida**: identifica el punto de entrada del robot y las posibles salidas (arriba, izquierda, derecha) en cada frame
- **Clasificación de escena**: determina si la trayectoria es recta, curva izquierda/derecha o intersección
- **Detección de flecha**: localiza flechas rojas y calcula su vector de dirección
- **Selección de mejor salida**: en intersecciones, elige la salida más alineada con la dirección de la flecha
- **Estimación de error de línea**: calcula la desviación horizontal del robot respecto al centro de la línea

## Estructura

```
├── Practica/
│   ├── entrega_final.py      # Pipeline principal: detección, clasificación y selección de salida
│   ├── segmentacion.py       # Segmentación HSV frame a frame
│   ├── clasificacion.py      # Utilidades de clasificación
│   ├── requirements.txt      # Dependencias
│   └── tasks_4mayo.py        # Ejercicios intermedios
├── Videos/                   # Videos de prueba (.avi, .mp4)
├── Imagenes/                 # Imágenes de calibración
├── marcas/                   # Imágenes de referencia de marcas (hombre, escalera, teléfono, mujer)
└── tareas_07_abril/          # Notebook de tareas previas
```

## Instalación

```bash
pip install -r Practica/requirements.txt
```

Requiere Python 3.10+.

## Uso

```bash
cd Practica
python entrega_final.py
```

El script procesa el video configurado en `main()` y genera `marked_entries_exits.avi` con los puntos de entrada/salida y la dirección elegida marcados sobre cada frame.

Para cambiar el video de entrada, modificar la variable `input_path` en `main()`:

```python
input_path = r'Videos/video2017-3-A.avi'
```

## Lógica de detección

### Segmentación

Cada frame se convierte a HSV y se aplican máscaras de color:

| Color | Rango HSV | Representa |
|-------|-----------|------------|
| Azul  | H: 100–140, S: 150–255 | Línea del camino |
| Rojo  | H: 0–10 / 160–180 | Flecha indicadora |
| Verde | resto | Piso |

### Clasificación de escena

Se ajusta una línea al contorno de la línea azul con `cv2.fitLine` y se analiza el ángulo resultante:

- `|ángulo| < 10°` → Línea recta
- `ángulo < 10°` → Curva derecha
- `ángulo > -10°` → Curva izquierda
- 2+ salidas detectadas → Intersección

### Selección de salida en intersecciones

Se calcula el vector de orientación de la flecha roja con `cv2.fitEllipse` y se elige la salida cuyo vector (desde la entrada) maximiza el producto punto con el vector de la flecha.

## Dependencias principales

- [OpenCV](https://opencv.org/) — procesamiento de video e imagen
- [NumPy](https://numpy.org/) — operaciones matriciales
- [Matplotlib](https://matplotlib.org/) — visualización y análisis de distribución HSV
