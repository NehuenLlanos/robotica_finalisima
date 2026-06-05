# Robótica — Proyecto Final

Sistema de visión por computadora para un robot seguidor de líneas. Procesa video en tiempo real para segmentar el camino, detectar entradas/salidas de escena, clasificar el tipo de trayectoria, reconocer señales y determinar la dirección a seguir a partir de flechas indicadoras.

## Funcionalidades

- **Segmentación de video**: separa la línea azul (camino), marcas rojas (flechas/señales) y piso usando el espacio de color HSV
- **Detección de entrada/salida**: identifica el punto de entrada del robot y las posibles salidas (arriba, izquierda, derecha) en cada frame
- **Clasificación de escena**: determina si la trayectoria es recta, curva izquierda/derecha o intersección
- **Reconocimiento de señales**: clasifica marcas rojas en el camino usando Momentos de Hu + KNN en 4 categorías: `man`, `stairs`, `telephone`, `woman`
- **Detección de flecha**: localiza flechas rojas y calcula su vector de dirección
- **Selección de mejor salida**: en intersecciones, elige la salida más alineada con la dirección de la flecha
- **Estimación de error de línea**: calcula la desviación horizontal del robot respecto al centro de la línea

## Estructura

```
├── Practica/
│   ├── entrega_final.py      # Pipeline principal: detección, clasificación y selección de salida
│   ├── segmentacion.py       # Segmentación HSV frame a frame
│   ├── clasificacion.py      # Clasificador KNN de señales con Momentos de Hu
│   ├── tasks_4mayo.py        # Ejercicios intermedios de detección de entradas/salidas
│   └── requirements.txt      # Dependencias
├── Videos/                   # Videos de prueba (.avi, .mp4)
├── Imagenes/                 # Imágenes de calibración
├── marcas/                   # Dataset de entrenamiento del clasificador
│   ├── man/
│   ├── stairs/
│   ├── telephone/
│   └── woman/
└── tareas_07_abril/          # Notebook de tareas previas
```

## Instalación

```bash
pip install -r Practica/requirements.txt
```

Requiere Python 3.10+.

## Uso

### Pipeline principal (seguimiento de línea + selección de salida)

```bash
cd Practica
python entrega_final.py
```

Procesa el video configurado en `main()` y genera `marked_entries_exits.avi` con los puntos de entrada/salida, tipo de escena y dirección elegida marcados sobre cada frame.

Para cambiar el video de entrada, modificar `input_path` en `main()`:

```python
input_path = r'Videos/video2017-3-A.avi'
```

### Clasificador de señales

```bash
cd Practica
python clasificacion.py
```

Entrena un KNN con las imágenes de `marcas/`, procesa un video y genera `Videos/trained.avi` con cada señal detectada etiquetada. Modificar `path` en el script para apuntar al video deseado.

---

## Lógica del sistema

### Segmentación

Cada frame se convierte a HSV y se aplican máscaras de color:

| Color | Rango HSV | Representa |
|-------|-----------|------------|
| Azul  | H: 100–140, S: 150–255 | Línea del camino |
| Rojo  | H: 0–10 / 160–180 | Flecha / señal |
| Verde | resto | Piso |

### Clasificación de escena

Se ajusta una línea al contorno azul con `cv2.fitLine` y se analiza el ángulo resultante:

| Condición | Escena |
|-----------|--------|
| 2+ salidas detectadas | Intersección |
| `\|ángulo\| < 10°` | Línea recta |
| `ángulo < 10°` | Curva derecha |
| `ángulo > -10°` | Curva izquierda |

### Reconocimiento de señales (clasificacion.py)

1. Se detectan contornos rojos en cada frame
2. Por cada contorno suficientemente grande (>300 px²), se extrae la región de interés
3. Se calculan los **Momentos de Hu** sobre la máscara roja — descriptor invariante a escala, rotación y traslación
4. Un clasificador **KNN** (entrenado con las imágenes de `marcas/`) predice la clase: `man`, `stairs`, `telephone` o `woman`
5. Se dibuja el bounding box y la etiqueta sobre el frame

### Selección de salida en intersecciones

Se calcula el vector de orientación de la flecha roja con `cv2.fitEllipse` y se elige la salida cuyo vector (desde la entrada) maximiza el producto punto con el vector de la flecha.

## Dependencias principales

- [OpenCV](https://opencv.org/) — procesamiento de video e imagen
- [NumPy](https://numpy.org/) — operaciones matriciales
- [scikit-learn](https://scikit-learn.org/) — clasificador KNN y métricas
- [Matplotlib](https://matplotlib.org/) — visualización y análisis de distribución HSV
