# -*- coding: utf-8 -*-
"""Pruebas automáticas del servicio (se ejecutan en cada push con GitHub Actions).

Umbrales (justificación en el informe):
  ACC_MIN = 0.98      -> criterio de calidad: no más de 2 pp bajo la base (base = 100 % en X_test).
                         En 90 comentarios equivale a tolerar como máximo 1 error.
  LAT_P95_MAX_MS = 20 -> criterio de velocidad del enunciado, medido de punta a punta
                         (validación + vectorizado + inferencia + respuesta JSON), 1 comentario por petición.
  TAM_MAX_KB = 81.9   -> criterio de recursos: 50 % de la referencia TFLite float32 (163,8 KB).
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as servicio

ACC_MIN = 0.98
LAT_P95_MAX_MS = 20.0
TAM_REFERENCIA_KB = 163.8
TAM_MAX_KB = 0.50 * TAM_REFERENCIA_KB
CLASES = {"malo", "bueno", "neutro"}

DATOS = Path(__file__).parent / "datos"
SUBCONJUNTO = json.load(open(DATOS / "subconjunto_test.json", encoding="utf-8"))
VECT_ESPERADO = json.load(open(DATOS / "vectorizado_esperado.json", encoding="utf-8"))

cliente = TestClient(servicio.app)


def pedir(texto):
    r = cliente.post("/clasificar", json={"texto": texto})
    assert r.status_code == 200, r.text
    return r.json()


# ---------- Contrato de la API ----------
def test_salud():
    r = cliente.get("/salud")
    assert r.status_code == 200
    assert r.json()["estado"] == "ok"


def test_formato_respuesta():
    r = pedir("excelente producto, llegó rápido")
    assert r["clase"] in CLASES
    assert set(r["probabilidades"]) == CLASES
    assert all(0.0 <= v <= 1.0 for v in r["probabilidades"].values())
    assert abs(sum(r["probabilidades"].values()) - 1) < 1e-2
    assert r["clase"] == max(r["probabilidades"], key=r["probabilidades"].get)


@pytest.mark.parametrize("cuerpo", [
    {"texto": ""}, {"texto": "   \n\t "}, {}, {"texto": None}, {"texto": 123},
    {"texto": "a" * 1001}, {"comentario": "campo equivocado"},
])
def test_entradas_invalidas_se_rechazan(cuerpo):
    r = cliente.post("/clasificar", json=cuerpo)
    assert r.status_code == 422


def test_texto_sin_palabras_conocidas_no_falla():
    r = pedir("zzzz qwerty 😀")
    assert r["clase"] in CLASES and r["palabras_desconocidas"] == 3


# ---------- Vectorizado idéntico al del entrenamiento ----------
def test_vectorizado_identico_a_textvectorization():
    """ids esperados calculados con TensorFlow (verificar_vectorizado.py) sobre X_test + casos especiales."""
    distintos = [c["texto"] for c in VECT_ESPERADO if servicio.vectorizar.ids(c["texto"]) != c["ids"]]
    assert not distintos, f"{len(distintos)} textos vectorizados distinto que en el entrenamiento: {distintos[:3]}"


# ---------- Calidad, velocidad y recursos ----------
def test_accuracy_subconjunto_fijo():
    aciertos = [pedir(c["texto"])["clase"] == c["clase"] for c in SUBCONJUNTO]
    acc = float(np.mean(aciertos))
    print(f"\naccuracy en subconjunto fijo ({len(aciertos)} comentarios): {acc:.4f}")
    assert acc >= ACC_MIN


def test_latencia_p95():
    textos = [c["texto"] for c in SUBCONJUNTO]
    for t in textos[:20]:  # calentamiento
        pedir(t)
    tiempos = []
    for i in range(200):
        t0 = time.perf_counter()
        pedir(textos[i % len(textos)])
        tiempos.append((time.perf_counter() - t0) * 1000)
    p95 = float(np.percentile(tiempos, 95))
    print(f"\nlatencia de punta a punta: media={np.mean(tiempos):.2f} ms  p95={p95:.2f} ms")
    assert p95 <= LAT_P95_MAX_MS


def test_tamano_modelo():
    kb = os.path.getsize(servicio.MODELO_PATH) / 1024
    print(f"\ntamaño del modelo: {kb:.1f} KB (máximo {TAM_MAX_KB:.1f} KB)")
    assert kb <= TAM_MAX_KB
