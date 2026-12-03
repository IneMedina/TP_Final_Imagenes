import cv2
import os

RUTA = "."

videos = sorted([archivo for archivo in os.listdir(RUTA)
                 if archivo.lower().endswith(".mp4")])

for nombre in videos:

    print("Reproduciendo:", nombre)

    cap = cv2.VideoCapture(os.path.join(RUTA, nombre))

    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if not cap.isOpened():
        print("No se pudo abrir el video")
        continue

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        reducido = cv2.resize(frame, (ancho // 3, alto // 3))

        cv2.imshow(nombre, reducido)

        if cv2.waitKey(max(1, int(1000 / fps))) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()