"""Ejemplo mínimo de inferencia con un modelo ONNX de YOLO.

El modelo no se versiona en el repositorio. Descargalo o exportalo aparte y
pasá su ruta por argumento o por la variable de entorno YOLO_MODEL.

Uso:
    python main.py --model models/yolo11n-pose.onnx --image 77.jpg
"""

import argparse
import os
import sys
from pathlib import Path

import cv2

from loaders.plotter import Plotter
from nn.model_onnx import ModelOnnx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inferencia ONNX con YOLO")
    parser.add_argument(
        "--model",
        default=os.getenv("YOLO_MODEL", "models/yolo11n-pose.onnx"),
        help="Ruta al archivo .onnx (default: $YOLO_MODEL o models/yolo11n-pose.onnx)",
    )
    parser.add_argument("--image", default="77.jpg", help="Imagen de entrada")
    parser.add_argument("--output", default="plot.jpg", help="Imagen de salida")
    parser.add_argument("--score", type=float, default=0.7, help="Umbral de confianza")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        sys.exit(
            f"No se encontró el modelo: {model_path}\n"
            "Descargá o exportá el .onnx y pasalo con --model o YOLO_MODEL."
        )

    image = cv2.imread(args.image)
    if image is None:
        sys.exit(f"No se pudo leer la imagen: {args.image}")

    model = ModelOnnx(str(model_path), args.score)
    result = model(image)
    output = Plotter().plot_results(image, result)
    cv2.imwrite(args.output, output)
    print(f"Resultado guardado en: {args.output}")


if __name__ == "__main__":
    main()
