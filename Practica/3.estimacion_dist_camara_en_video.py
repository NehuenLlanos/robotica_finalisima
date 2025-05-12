import cv2
import numpy as np
import os

# Parámetros
KNOWN_DIAMETER = 3.3  # cm
FOCAL_LENGTH = 1397.72  # de la calibración

video_path = os.path.join(os.getcwd(), '..', 'Videos', 'videoE.mp4')
video_path = os.path.abspath(video_path)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error al abrir el archivo de video")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

output_path = os.path.join(os.path.dirname(video_path), 'video_procesado_con_distancia.mp4')

out = cv2.VideoWriter(output_path, 
                      cv2.VideoWriter_fourcc(*'mp4v'), 
                      fps, 
                      (frame_width, frame_height))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    lower_blue = np.array([100, 100, 40])
    upper_blue = np.array([130, 255, 255])
    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        c = max(contours, key=cv2.contourArea)
        ((x, y), radius) = cv2.minEnclosingCircle(c)

        if radius > 1:
            diameter_in_pixels = 2 * radius
            distance = (KNOWN_DIAMETER * FOCAL_LENGTH) / diameter_in_pixels

            cv2.circle(frame, (int(x), int(y)), int(radius), (0, 255, 0), 2)
            cv2.putText(frame, f"{distance:.2f} cm", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    out.write(frame)

    cv2.imshow("Procesando", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
