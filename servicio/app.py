# -*- coding: utf-8 -*-
"""Servicio de clasificación de comentarios (Evaluación 4).

Ejecutar:  uvicorn app:app --host 0.0.0.0 --port 8000   (desde la carpeta servicio/)
Variables de entorno opcionales:
  MODELO_PATH        ruta del modelo .tflite (por defecto modelo/modelo_dr.tflite)
  VOCABULARIO_PATH   ruta del vocabulario (por defecto vocabulario.json)
No depende de TensorFlow: usa ai-edge-litert (intérprete TFLite liviano) y numpy.
"""
import hashlib
import os
import threading
import time
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from vectorizador import Vectorizador

AQUI = Path(__file__).resolve().parent
MODELO_PATH = Path(os.getenv("MODELO_PATH", AQUI / "modelo" / "modelo_dr.tflite"))
VOCABULARIO_PATH = Path(os.getenv("VOCABULARIO_PATH", AQUI / "vocabulario.json"))
# MISMO orden que en el entrenamiento de la Evaluación 3: {'malo': 0, 'bueno': 1, 'neutro': 2}
CLASES = ["malo", "bueno", "neutro"]

vectorizar = Vectorizador(VOCABULARIO_PATH)

interprete = Interpreter(model_path=str(MODELO_PATH), num_threads=1)
interprete.allocate_tensors()
_ENTRADA = interprete.get_input_details()[0]["index"]
_SALIDA = interprete.get_output_details()[0]["index"]
_candado = threading.Lock()  # el intérprete TFLite no es seguro entre hilos
VERSION_MODELO = hashlib.sha256(MODELO_PATH.read_bytes()).hexdigest()[:12]
INICIO = time.time()


def predecir(x: np.ndarray) -> np.ndarray:
    with _candado:
        interprete.set_tensor(_ENTRADA, x)
        interprete.invoke()
        return interprete.get_tensor(_SALIDA)[0].copy()


app = FastAPI(title="Clasificador de comentarios", version="1.0.0")


class Comentario(BaseModel):
    texto: str = Field(min_length=1, max_length=1000, description="Comentario del cliente")

    @field_validator("texto")
    @classmethod
    def no_vacio(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("el comentario no puede estar vacío ni contener solo espacios")
        return v


@app.get("/salud")
def salud():
    return {"estado": "ok", "modelo": MODELO_PATH.name, "version_modelo": VERSION_MODELO,
            "tamano_vocabulario": vectorizar.tamano, "segundos_activo": round(time.time() - INICIO, 1)}


@app.post("/clasificar")
def clasificar(c: Comentario):
    t0 = time.perf_counter()
    x = vectorizar(c.texto)
    p = predecir(x)
    return {
        "clase": CLASES[int(p.argmax())],
        "probabilidades": {k: round(float(v), 4) for k, v in zip(CLASES, p)},
        "palabras_desconocidas": int(sum(1 for i in x[0] if i == 1)),
        "version_modelo": VERSION_MODELO,
        "latencia_ms": round((time.perf_counter() - t0) * 1000, 3),
    }
