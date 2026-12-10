# =====================================================================
#  PROCESAMIENTO DE IMÁGENES - TP N°3: CINCO DADOS
# ---------------------------------------------------------------------
#  PUNTO A: detectar los frames en los que los dados están quietos.
#  PUNTO B: informar por consola el valor de cada dado en cada tirada.
#  PUNTO C: generar un video por tirada con bounding box, id y valor.
# =====================================================================

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter  # Cuenta cuántas veces se repite cada elemento de una lista.


# =====================================================================
#  CONFIGURACIÓN
# =====================================================================

RUTA = "."  # Carpeta actual: el .py y los .mp4 deben estar juntos.
videos = sorted([nombre for nombre in os.listdir(RUTA)
                 if nombre.lower().endswith(".mp4")])

UMBRAL_MOVIMIENTO = 1.0  # Cambio promedio entre frames por debajo del cual consideramos "sin movimiento".
TIEMPO_MINIMO = 0.15     # Segundos seguidos sin movimiento para confirmar que los dados están quietos.
UMBRAL_DADO = 10         # Cambio promedio DENTRO del recuadro de cada dado por debajo del cual el dado está quieto.

# Por qué estos valores:
# - UMBRAL_MOVIMIENTO: con 0.65 la tirada 2 no tenía intervalos válidos; con 1.0 funcionan los 4 videos.
# - TIEMPO_MINIMO: antes pedíamos 8 frames fijos. Probando con un video a 15 FPS no se detectaba
#   ningún reposo (8 frames a 15 FPS = 0.53 s, y los dados están quietos menos que eso).
#   Por eso lo pedimos en segundos y lo pasamos a frames según los FPS de cada video.
# - UMBRAL_DADO: mirando los videos, un dado que todavía rueda da valores de 16 a 38,
#   y un dado quieto da entre 0 y 9. Por eso cortamos en 10.

# PUNTO C: carpeta donde se guardan los videos resultantes.
# Va aparte para que, al volver a correr el programa, no se lean como videos de entrada.
CARPETA_SALIDA = "resultados"
os.makedirs(CARPETA_SALIDA, exist_ok=True)  # Si no existe, la crea.


# =====================================================================
#  FUNCIÓN 1: ENCONTRAR LOS DADOS EN UN FRAME (se usa en A, B y C)
# ---------------------------------------------------------------------
#  0) Buscamos el paño verde: los dados solo pueden estar adentro.
#  1) Máscara de color: nos quedamos con los píxeles rojos (los dados).
#  2) Componentes conectadas: cada grupo de píxeles rojos es un candidato.
#  3) Filtramos por área, forma y posición para quedarnos solo con los dados.
#  Devuelve una lista de recuadros (x, y, ancho, alto), uno por dado.
# =====================================================================

def detectar_dados(frame):
    # OpenCV guarda las imágenes en orden (Azul, Verde, Rojo).
    azul = frame[:, :, 0].astype(np.float32)
    verde = frame[:, :, 1].astype(np.float32)
    rojo = frame[:, :, 2].astype(np.float32)

    # 0) Paño verde. La mesa de madera también "es roja" y pasa la máscara del paso 1:
    #    si el video está filmado distinto, pedazos de mesa podrían parecer dados.
    #    Por eso nos quedamos solo con lo que está adentro del paño.
    #    - Máscara de verde: píxeles donde el verde predomina.
    #    - El paño es la componente verde más grande.
    #    - Su envolvente convexa "tapa" los agujeros que dejan los dados encima.
    mascara_verde = ((verde > rojo) & (verde > azul)).astype(np.uint8) * 255
    contornos, _ = cv2.findContours(mascara_verde, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pano = max(contornos, key=cv2.contourArea)  # Contorno verde más grande = paño.
    envolvente = cv2.convexHull(pano)

    # 1) Máscara: blanco donde predomina el rojo, negro en el resto (paño verde).
    mascara = (rojo > verde * 1.2) & (rojo > azul * 1.1)
    mascara = mascara.astype(np.uint8) * 255

    # 2) Componentes conectadas con 8 vecinos.
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(mascara, connectivity=8)

    # 3) Filtro por área relativa y relación ancho/alto.
    #    - Con área > 0.0001 aparecían 7 candidatos en la tirada 1 (manchitas de la mesa).
    #    - Con 0.0003 < área < 0.02 quedan solo los dados.
    #    - Proporción entre 0.5 y 2: los dados inclinados no se ven perfectamente cuadrados.
    area_imagen = frame.shape[0] * frame.shape[1]
    dados = []
    for i in range(1, n):  # La etiqueta 0 es el fondo.
        x, y, w, h, area = stats[i]
        proporcion = w / h
        porcentaje_area = area / area_imagen
        # Centro del candidato: tiene que estar adentro del paño (>= 0 significa adentro o en el borde).
        centro = (float(x + w/2), float(y + h/2))
        adentro_del_pano = cv2.pointPolygonTest(envolvente, centro, False) >= 0
        if 0.0003 < porcentaje_area < 0.02 and 0.5 < proporcion < 2.0 and adentro_del_pano:
            dados.append((x, y, w, h))

    # Ordenamos de izquierda a derecha: así D1 es siempre el dado de más a la izquierda.
    dados.sort()
    return dados


# =====================================================================
#  FUNCIÓN 2: CONTAR LOS PUNTOS DE UN DADO (PUNTO B)
# ---------------------------------------------------------------------
#  En la máscara de rojo, el dado queda blanco y cada punto queda como
#  un agujero negro. Contando los agujeros sabemos cuánto salió.
#  1) Recortamos el dado.
#  2) Armamos la máscara de rojo.
#  3) La invertimos: los puntos pasan a ser blancos.
#  4) Contamos los grupos blancos que son puntos de verdad: los puntos de
#     un dado son todos del mismo tamaño, así que comparamos cada hueco
#     con el más grande (el ruido es mucho más chico que un punto).
# =====================================================================

def contar_puntos(frame, x, y, w, h):
    # 1) Recorte: solo el dado.
    recorte = frame[y:y+h, x:x+w]

    # 2) Máscara de rojo (igual que en detectar_dados): dado = blanco, puntos = negro.
    azul = recorte[:, :, 0].astype(np.float32)
    verde = recorte[:, :, 1].astype(np.float32)
    rojo = recorte[:, :, 2].astype(np.float32)
    mascara = (rojo > verde * 1.2) & (rojo > azul * 1.1)
    mascara = mascara.astype(np.uint8) * 255

    # 3) Invertimos: connectedComponentsWithStats busca grupos BLANCOS.
    invertida = 255 - mascara

    # 4) Buscamos los grupos blancos (candidatos a puntos).
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(invertida, connectivity=8)

    # Juntamos el área de los huecos internos.
    # Las esquinas del recorte (fondo verde) tocan el borde; un punto nunca lo toca.
    areas = []
    for i in range(1, n):  # La etiqueta 0 es el fondo.
        px, py, pw, ph, area = stats[i]
        toca_borde = px == 0 or py == 0 or px + pw == w or py + ph == h
        if not toca_borde:
            areas.append(area)

    if not areas:
        return 0

    # Descartamos el ruido comparando con el hueco más grande.
    # Antes usábamos "más del 0.5% del dado", pero con un video de menor resolución
    # los puntos quedan de ~10 píxeles y ese filtro borraba puntos reales.
    mayor = max(areas)
    puntos = sum(1 for a in areas if a > 0.4 * mayor)

    return puntos  # Cantidad de puntos = valor del dado.


# =====================================================================
#  PROCESAMIENTO DE CADA VIDEO
# ---------------------------------------------------------------------
#  Cada video se recorre DOS veces:
#  1ra pasada (PUNTOS A y B): detectamos el reposo y leemos los valores.
#  2da pasada (PUNTO C): grabamos el video nuevo con los recuadros.
#  Hacen falta dos pasadas porque el reposo se confirma recién después
#  de MINIMO_FRAMES frames: en la 1ra pasada todavía no sabemos que los
#  primeros frames quietos lo eran.
# =====================================================================

for nombre in videos:
    print("\nVideo:", nombre)
    cap = cv2.VideoCapture(os.path.join(RUTA, nombre))
    if not cap.isOpened():
        print("No se pudo abrir")
        continue

    # Cantidad de frames quietos necesarios según los FPS de este video (mínimo 3).
    # Ej: a 30 FPS -> 0.15 * 30 = 4 frames; a 15 FPS -> 3 frames.
    fps_video = cap.get(cv2.CAP_PROP_FPS)
    MINIMO_FRAMES = max(3, round(TIEMPO_MINIMO * fps_video))

    # Variables de control
    anterior = None          # Frame anterior en grises.
    dados_anteriores = None  # Posiciones de los cinco dados en el frame anterior.
    quietos = 0              # Frames seguidos que cumplen las condiciones de reposo.
    separacion = 0           # Frames seguidos que NO las cumplen.
    ya_mostrado = False      # Evita mostrar dos veces el mismo reposo.
    numero = 0               # Número del frame actual.
    encontrados = 0          # Cantidad de reposos detectados.
    frames_quietos = []      # PUNTO A: todos los frames con dados quietos.
    lecturas = []            # PUNTO B: valores leídos en cada frame quieto, ej: (2, 4, 1, 1, 3).
    dados_por_frame = {}     # PUNTO C: posición de los dados en cada frame estable, ej: {58: [(x,y,w,h), ...]}.

    # =================================================================
    #  1ra PASADA: PUNTOS A y B
    # =================================================================

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if anterior is not None:

            # ---------------------------------------------------------
            #  PUNTO A: ¿están quietos los dados?
            #  Condición 1: el frame casi no cambió respecto al anterior.
            #  Condición 2: hay 5 dados y no se movieron de lugar.
            #  Condición 3: ningún dado sigue girando en el lugar.
            # ---------------------------------------------------------

            # Condición 1: diferencia promedio entre este frame y el anterior.
            # Restamos como float para evitar desbordamiento en uint8.
            diferencia = np.abs(gris.astype(np.float32) - anterior.astype(np.float32))
            movimiento = np.mean(diferencia)

            if movimiento < UMBRAL_MOVIMIENTO:
                dados = detectar_dados(frame)
                estable = False

                # Condición 2: hay 5 dados y cada uno está cerca de donde estaba antes.
                if len(dados) == 5:
                    if dados_anteriores is None:
                        estable = True  # Primer frame válido del intervalo.
                    else:
                        centros = [(x+w/2, y+h/2) for x, y, w, h in dados]
                        centros_ant = [(x+w/2, y+h/2) for x, y, w, h in dados_anteriores]
                        ancho_medio = sum(w for x, y, w, h in dados) / 5
                        usados = []
                        estable = True
                        # A cada dado le buscamos el centro anterior más cercano.
                        for cx, cy in centros:
                            opciones = []
                            for j, (px, py) in enumerate(centros_ant):
                                if j not in usados:
                                    distancia = ((cx-px)**2 + (cy-py)**2)**0.5
                                    opciones.append((distancia, j))
                            distancia, j = min(opciones)
                            usados.append(j)
                            # Si se movió más del 20% de su ancho, no está quieto.
                            if distancia > 0.2 * ancho_medio:
                                estable = False

                    # Condición 3: movimiento DENTRO del recuadro de cada dado.
                    # La condición 1 mira toda la imagen: un solo dado girando despacio cambia muy
                    # pocos píxeles del total y pasa desapercibido. Por eso restamos el frame actual
                    # y el anterior solo en la zona de cada dado.
                    # Ej: en la tirada 1, el D2 seguía girando en los frames 58 a 67 sin cambiar casi
                    # de lugar, y sin esta condición se marcaba como quieto antes de tiempo.
                    for x, y, w, h in dados:
                        zona_actual = gris[y:y+h, x:x+w].astype(np.float32)
                        zona_anterior = anterior[y:y+h, x:x+w].astype(np.float32)
                        movimiento_dado = np.mean(np.abs(zona_actual - zona_anterior))
                        if movimiento_dado > UMBRAL_DADO:
                            estable = False

                if estable:
                    quietos += 1
                    separacion = 0
                    dados_anteriores = dados
                    dados_por_frame[numero] = dados  # PUNTO C: guardamos dónde está cada dado.

                    # Guardamos los frames quietos.
                    # Al llegar a MINIMO_FRAMES confirmamos el reposo y sumamos también los anteriores.
                    if quietos == MINIMO_FRAMES:
                        frames_quietos.extend(range(numero - quietos + 1, numero + 1))
                    elif quietos > MINIMO_FRAMES:
                        frames_quietos.append(numero)

                    # -----------------------------------------------------
                    #  PUNTO B: leemos el valor de los 5 dados en este frame.
                    # -----------------------------------------------------
                    if quietos >= MINIMO_FRAMES:
                        valores = tuple(contar_puntos(frame, x, y, w, h) for x, y, w, h in dados)
                        lecturas.append(valores)

                    # Mostramos una imagen de control del primer frame de cada reposo.
                    if quietos >= MINIMO_FRAMES and not ya_mostrado:
                        encontrados += 1
                        ya_mostrado = True
                        print("Frame", numero, ": cinco dados aparentemente quietos")

                        resultado = frame.copy()
                        # Dibujamos cada dado con su recuadro y, arriba, solo su valor (ej: 4).
                        # El id (D1, D2...) va en la consola y en el video del PUNTO C.
                        for i, (x, y, w, h) in enumerate(dados):
                            cv2.rectangle(resultado, (x, y), (x+w, y+h), (0, 255, 0), 3)
                            texto_dado = str(valores[i])
                            cv2.putText(resultado, texto_dado, (x, y - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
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

            # La tirada 4 tenía dos intervalos separados por un frame.
            # No mostramos otro reposo hasta ver 3 frames seguidos con movimiento.
            if separacion > 2:
                ya_mostrado = False

        anterior = gris.copy()
        numero += 1

    cap.release()

    # =================================================================
    #  RESULTADOS POR CONSOLA
    # =================================================================

    # PUNTO A: rango de frames con dados quietos.
    print("Reposos detectados:", encontrados)
    if frames_quietos:
        print("Frames con dados quietos:", frames_quietos[0], "a", frames_quietos[-1],
              "(", len(frames_quietos), "frames )")

    # PUNTO B: valor de cada dado.
    # Algún frame puede leerse mal (dado algo borroso), así que nos quedamos con la
    # lectura que MÁS SE REPITIÓ en todo el reposo (votación).
    if lecturas:
        valores_finales = Counter(lecturas).most_common(1)[0][0]
        texto = ", ".join(f"D{i+1}-{v}" for i, v in enumerate(valores_finales))
        print("Valores obtenidos:", texto)

    # =================================================================
    #  2da PASADA: PUNTO C - GRABAR EL VIDEO RESULTANTE
    # -----------------------------------------------------------------
    #  Volvemos a leer el video desde el principio y copiamos cada frame
    #  al video nuevo. Si el frame es de dados quietos, antes le dibujamos
    #  a cada dado su recuadro y su etiqueta (ej: D1-2).
    # =================================================================

    if not lecturas:
        continue  # Si no hubo reposo, no hay nada que dibujar.

    cap = cv2.VideoCapture(os.path.join(RUTA, nombre))

    # Datos del video original: el de salida tiene que tener el mismo tamaño y FPS.
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    # Objeto para escribir el video (igual que en el ejemplo del profesor).
    nombre_salida = os.path.join(CARPETA_SALIDA, nombre.replace(".mp4", "_resultado.mp4"))
    out = cv2.VideoWriter(nombre_salida, cv2.VideoWriter_fourcc(*'mp4v'), fps, (ancho, alto))

    numero = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Solo dibujamos en los frames donde los dados están quietos (PUNTO A).
        if numero in frames_quietos:
            for i, (x, y, w, h) in enumerate(dados_por_frame[numero]):
                # Recuadro verde alrededor del dado.
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 3)
                # Etiqueta arriba del recuadro: id + valor final de la votación (PUNTO B).
                etiqueta = f"D{i+1}-{valores_finales[i]}"
                cv2.putText(frame, etiqueta, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        out.write(frame)  # Escribimos el frame (dibujado o no) en el video nuevo.
        numero += 1

    cap.release()
    out.release()
    print("Video guardado:", nombre_salida)