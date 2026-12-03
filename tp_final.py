
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

RUTA = "."  # Carpeta actual: el .py y los .mp4 deben estar juntos.
videos = sorted([nombre for nombre in os.listdir(RUTA)
                 if nombre.lower().endswith(".mp4")])

# ENCONTRAR LOS DADOS EN UN FRAME

def detectar_dados(frame):
    # Unidad de color: OpenCV guarda las imágenes en (Azul, Verde, Rojo).
    azul = frame[:, :, 0].astype(np.float32)
    verde = frame[:, :, 1].astype(np.float32)
    rojo = frame[:, :, 2].astype(np.float32)

    # Conservamos píxeles donde predomina el rojo y no el verde del fondo.
    mascara = (rojo > verde * 1.2) & (rojo > azul * 1.1)
    mascara = mascara.astype(np.uint8) * 255  # Imagen binaria.

    # componentes conectadas con ocho vecinos.
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(mascara, connectivity=8)
    area_imagen = frame.shape[0] * frame.shape[1]
    dados = []
    for i in range(1, n):  # La etiqueta 0 corresponde al fondo.
        x, y, w, h, area = stats[i]
        proporcion = w / h
        porcentaje_area = area / area_imagen

        # con área > 100 detectábamos manchitas de la mesa.
        # Con 0.0001 de área relativa salían 7 candidatos en la tirada 1.
        # Subimos a 0.0003 y agregamos relación ancho/alto flexible (0.5 a 2),
        # porque los dados inclinados no se ven perfectamente cuadrados.
        if 0.0003 < porcentaje_area < 0.02 and 0.5 < proporcion < 2.0:
            dados.append((x, y, w, h))
    return dados


# LEER FRAMES Y DETECTAR REPOSO

UMBRAL_MOVIMIENTO = 1.0
MINIMO_FRAMES = 8

# con umbral 0.65 la tirada 2 no tenía intervalos válidos.
# Lo subimos a 1.0 para probar los cuatro videos; NO es un valor universal.
# Además del poco movimiento, pedimos cinco dados con posiciones estables.

for nombre in videos:
    print("\nVideo:", nombre)
    cap = cv2.VideoCapture(os.path.join(RUTA, nombre))  # Ejemplo del profesor.
    if not cap.isOpened():
        print("No se pudo abrir")
        continue

    anterior = None          # Frame anterior en gris.
    dados_anteriores = None # Posiciones de los cinco dados en el frame anterior.
    quietos = 0            # Cantidad de frames seguidos que cumplen condiciones.
    separacion = 0         # Cuántos frames dejamos de cumplirlas.
    ya_mostrado = False    # Evita repetir imágenes del mismo reposo.
    numero = 0
    encontrados = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # grises.
        if anterior is not None:
            # Restamos matrices como float para evitar desbordamiento.
            diferencia = np.abs(gris.astype(np.float32) - anterior.astype(np.float32))
            movimiento = np.mean(diferencia)  # Promedio de cambios entre frames.

            if movimiento < UMBRAL_MOVIMIENTO:
                dados = detectar_dados(frame)
                estable = False

                if len(dados) == 5:
                    if dados_anteriores is None:
                        estable = True  # Primera imagen válida del intervalo.
                    else:
                        # Comparar posiciones sin depender del orden de etiquetas.
                        centros = [(x+w/2, y+h/2) for x, y, w, h in dados]
                        centros_ant = [(x+w/2, y+h/2) for x, y, w, h in dados_anteriores]
                        ancho_medio = sum(w for x, y, w, h in dados) / 5
                        usados = []
                        estable = True
                        for cx, cy in centros:
                            opciones = []
                            for j, (px, py) in enumerate(centros_ant):
                                if j not in usados:
                                    distancia = ((cx-px)**2 + (cy-py)**2)**0.5
                                    opciones.append((distancia, j))
                            distancia, j = min(opciones)
                            usados.append(j)
                            if distancia > 0.2 * ancho_medio:
                                estable = False

                if estable:
                    quietos += 1
                    separacion = 0
                    dados_anteriores = dados
                    if quietos >= MINIMO_FRAMES and not ya_mostrado:
                        encontrados += 1
                        ya_mostrado = True
                        print("Frame", numero, ": cinco dados aparentemente quietos")

                        resultado = frame.copy()
                        for x, y, w, h in dados:
                            cv2.rectangle(resultado, (x, y), (x+w, y+h), (0, 255, 0), 3)
                        plt.figure(figsize=(5, 8))
                        plt.imshow(cv2.cvtColor(resultado, cv2.COLOR_BGR2RGB))
                        plt.title(nombre + " - Frame " + str(numero))
                        plt.axis("off")
                        plt.show()
                else:
                    quietos = 0
                    dados_anteriores = None
                    separacion += 1
            else:
                quietos = 0
                dados_anteriores = None
                separacion += 1

            # la tirada 4 tenía dos intervalos separados por un frame.
            # No permitimos mostrar otro resultado hasta detectar 3 frames sin reposo.
            if separacion > 2:
                ya_mostrado = False

        anterior = gris.copy()
        numero += 1

    cap.release()
    print("Reposos detectados:", encontrados)



