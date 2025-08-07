import cv2
import numpy as np
import matplotlib.pyplot as plt

# Cargar imagen
image = cv2.imread('descargar.jpg')  # Cambiá esto por tu imagen
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convertir de BGR a RGB

# Redimensionar (opcional, para que no sea muy pesada)
image_resized = cv2.resize(image, (200, 200))

# Convertir a array de píxeles
pixel_values = image_resized.reshape((-1, 3))
pixel_values = np.float32(pixel_values)

# Definir criterios y cantidad de clusters
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
k = 3  # Número de segmentos
_, labels, centers = cv2.kmeans(pixel_values, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

# Convertir centros a enteros y reconstruir imagen segmentada
centers = np.uint8(centers)
segmented_image = centers[labels.flatten()]
segmented_image = segmented_image.reshape(image_resized.shape)

# Mostrar original y segmentada
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title('Imagen Original')
plt.imshow(image_resized)
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title('Imagen Segmentada (K = {})'.format(k))
plt.imshow(segmented_image)
plt.axis('off')

plt.tight_layout()
plt.show()
