# TP Final — Procesamiento Avanzado de Imágenes
 
**Licenciatura en Ciencia de Datos — Universidad Austral**
 
**Integrantes:** Marull Victoria, Medina Inés, Sevilla Paz

**Profesor:** Gonzalo Daniel Sad
 
## Problema: Cinco dados
 
El programa procesa videos de tiradas de cinco dados y:
 
- **Punto A:** detecta los frames en los que los dados están quietos.
- **Punto B:** informa por consola el valor de cada dado (ej: `D1-2, D2-4, D3-1, D4-1, D5-3`).
- **Punto C:** genera un video por tirada con el bounding box, el identificador y el valor de cada dado mientras están en reposo.
 
## Contenido del repositorio
 
| Archivo | Descripción |
|---|---|
| `tp_final.py` | Script principal: resuelve los puntos A, B y C. |
| `reproducir_videos.py` | Script auxiliar: reproduce los videos de entrada para verlos. |
| `tirada_1.mp4` a `tirada_4.mp4` | Videos de entrada. |
| `resultados/` | Videos generados por `tp_final.py` (Punto C). |
| `Informe_TP_Final.pdf` | Informe con el desarrollo, las dificultades y las conclusiones. |
| `UA_LCD_PDI_TP3.pdf` | Consigna del trabajo. |
 
## Requisitos
 
- Python 3.9 o superior.
- Librerías: OpenCV, NumPy y Matplotlib.
 
Para instalarlas:
 
```bash
pip install opencv-python numpy matplotlib
```
 
## Cómo ejecutar
 
1. Clonar el repositorio y entrar a la carpeta:
 
   ```bash
   git clone https://github.com/IneMedina/TP_Final_Imagenes.git
   cd TP_Final_Imagenes
   ```
 
2. Verificar que los videos `.mp4` estén en la misma carpeta que `tp_final.py`.
   El programa procesa **todos** los archivos `.mp4` de la carpeta, así que para probar con otro video alcanza con copiarlo ahí.
 
### Script principal: `tp_final.py`
 
```bash
python tp_final.py
```
 
Para cada video:
 
- Se abre una imagen de control con los dados detectados y su valor. **Hay que cerrar esa ventana para que el programa siga con el siguiente video.**
- Por consola se muestra el rango de frames en reposo (Punto A) y el valor de cada dado (Punto B). Ejemplo:
 
  ```
  Video: tirada_1.mp4
  Frame 71 : cinco dados aparentemente quietos
  Reposos detectados: 1
  Frames con dados quietos: 68 a 79 ( 12 frames )
  Valores obtenidos: D1-2, D2-4, D3-1, D4-1, D5-3
  Video guardado: resultados/tirada_1_resultado.mp4
  ```
 
- Se guarda el video resultante en la carpeta `resultados/` (Punto C). Si la carpeta no existe, se crea automáticamente.
 
Los dados se numeran de izquierda a derecha según su posición en la imagen (D1 es el de más a la izquierda).
 
### Script auxiliar: `reproducir_videos.py`
 
```bash
python reproducir_videos.py
```
 
Reproduce los videos de entrada uno detrás del otro. Presionar `q` para pasar al siguiente.
 
## Resultados obtenidos
 
| Video | D1 | D2 | D3 | D4 | D5 |
|---|---|---|---|---|---|
| tirada_1.mp4 | 2 | 4 | 1 | 1 | 3 |
| tirada_2.mp4 | 3 | 1 | 2 | 2 | 3 |
| tirada_3.mp4 | 2 | 2 | 2 | 2 | 4 |
| tirada_4.mp4 | 2 | 5 | 2 | 2 | 3 |
 
## Nota sobre los videos resultantes
 
Los videos de `resultados/` se graban con el codec `mp4v`. El reproductor integrado de VS Code no los abre, pero sí se reproducen con el reproductor de Windows o con VLC.
 
