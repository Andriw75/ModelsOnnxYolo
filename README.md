# ModelsOnnxYolo

Ejemplos mínimos para cargar modelos **ONNX de YOLO** (detección y pose) con
`onnxruntime` y dibujar los resultados con OpenCV.

## Requisitos

- Python 3.10+
- `pip install -r requirements.txt`

## Modelo

Los pesos **no** se versionan. Exportá el modelo desde Ultralytics o descargá
uno compatible y guardalo, por ejemplo, en `models/yolo11n-pose.onnx`.

El código lee la tarea, el tamaño de entrada y los nombres de clases desde la
metadata del propio `.onnx`, así que sirve para modelos de detección o pose.

## Uso

```bash
python main.py --model models/yolo11n-pose.onnx --image 77.jpg
```

También podés usar variables de entorno:

```bash
set YOLO_MODEL=models/yolo11n-pose.onnx
python main.py
```

Salida: `plot.jpg` con las detecciones dibujadas.

## Estructura

- `nn/model.py` — clase base y preprocesamiento.
- `nn/model_onnx.py` — carga y ejecución con ONNX Runtime.
- `nn/process.py` — letterbox y postproceso.
- `loaders/plotter.py` — dibujo de cajas, keypoints y etiquetas.
- `loaders/stream.py` — ejemplo de lectura desde stream.

## Licencia

El código de este repositorio está bajo MIT (ver `LICENCE`). Los pesos de YOLO
tienen su propia licencia (Ultralytics suele usar AGPL-3.0); revisala antes de
redistribuirlos o usarlos comercialmente.
