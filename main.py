import cv2
import os
import numpy as np

# Crear carpeta de salida si no existe
if not os.path.exists("output"):
    os.makedirs("output")

# ---------- 1. Lectura y visualización de imagen ----------
imagen_path = "data/imagen1.jpg"
imagen = cv2.imread(imagen_path)

image_as_np = np.array(imagen)


# Aplicacion de filtro mas complejo de 5x5
kernel = np.array(
    [
        [1, 4, 6, 4, 1],
        [4, 16, 24, 16, 4],
        [6, 24, 36, 24, 6],
        [4, 16, 24, 16, 4],
        [1, 4, 6, 4, 1],
    ],
    dtype=np.float32,
)

kernel /= 256.0  # Normalizar el kernel

test_image_as_np = cv2.filter2D(image_as_np, -1, kernel)
cv2.imwrite("output/imagen_filtrada.jpg", test_image_as_np)

print(f"Muestra de la imagen como array numpy:\n{image_as_np}")

if imagen is None:
    raise FileNotFoundError(f"No se encontró la imagen en {imagen_path}")

# Guardar copia original
cv2.imwrite("output/imagen_original.jpg", imagen)

# ---------- 2. Conversión a escala de grises ----------
gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
cv2.imwrite("output/imagen_gris.jpg", gris)

# ---------- 3. Aplicación de filtro (desenfoque gaussiano) ----------
blur = cv2.GaussianBlur(imagen, (15, 15), 0)
cv2.imwrite("output/imagen_blur.jpg", blur)

# ---------- 4. Detección de bordes ----------
bordes = cv2.Canny(gris, 100, 200)
cv2.imwrite("output/imagen_bordes.jpg", bordes)

# ---------- 5. Lectura de video y extracción de fotograma ----------
video_path = "data/video.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise FileNotFoundError(f"No se pudo abrir el video en {video_path}")

# Ir al segundo 5 (aprox. frame 150 si el video está en 30 fps)
cap.set(cv2.CAP_PROP_POS_MSEC, 5000)
ret, frame = cap.read()

if ret:
    cv2.imwrite("output/frame_5s.jpg", frame)
else:
    print("No se pudo extraer el fotograma en el segundo 5.")

# Cortar los primeros 10 segundos del video y guardarlo
cap.set(cv2.CAP_PROP_POS_MSEC, 0)  # Reiniciar al inicio del video
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter("output/video_cortado.mp4", fourcc, fps, (width, height))
for i in range(int(fps * 10)):  # 10 segundos
    ret, frame = cap.read()
    if not ret:
        break
    out.write(frame)
out.release()

# Convertir el video de 10 segundos a escala de grises iterando frame por frame y guardarlo
cap.set(cv2.CAP_PROP_POS_MSEC, 0)  # Reiniciar al
out_gray = cv2.VideoWriter(
    "output/video_gris.mp4", fourcc, fps, (width, height), isColor=False
)
for i in range(int(fps * 10)):  # 10 segundos
    ret, frame = cap.read()
    if not ret:
        break
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    out_gray.write(gray_frame)
out_gray.release()
cap.release()
print("Procesamiento finalizado. Revisa la carpeta 'output'.")
