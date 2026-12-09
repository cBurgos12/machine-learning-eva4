# -*- coding: utf-8 -*-
"""Verifica que el vectorizado del servicio (sin TensorFlow) es idéntico al TextVectorization
del entrenamiento, sobre todo X_test y sobre casos con tildes, eñes, mayúsculas y signos.
También compara la versión "ingenua" (str.lower() de Python) para mostrar por qué falla,
y verifica que el servicio predice la misma clase que el modelo Keras en todo X_test.

Ejecutar desde la raíz del proyecto:  python optimizacion/verificar_vectorizado.py
Genera: servicio/tests/datos/vectorizado_esperado.json  (lo usa la CI, que no tiene TensorFlow)
        artefactos/verificacion.json
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import json
import re
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from keras import layers

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "servicio"))
from vectorizador import Vectorizador  # noqa: E402

datos = json.load(open(RAIZ / "servicio/tests/datos/x_test.json", encoding="utf-8"))
vocab = json.load(open(RAIZ / "servicio/vocabulario.json", encoding="utf-8"))

# TextVectorization de referencia con el vocabulario guardado (idéntico al adaptado en el split)
tv = layers.TextVectorization(max_tokens=2000, output_mode="int", output_sequence_length=20,
                              vocabulary=vocab[2:])  # sin '' ni '[UNK]', que agrega solo
assert tv.get_vocabulary() == vocab

ESPECIALES = [
    "Llegó rápido y es excelente",
    "LLEGÓ RÁPIDO, ¡INCREÍBLE!",
    "¿Qué pasó con mi envío? Nunca llegó...",
    "El diseño es bonito; la atención, pésima.",
    "Niño, año, señal: ÑANDÚ",
    "  espacios   múltiples\ty\ttabuladores\nsaltos  ",
    "palabra con espacio no separable",
    "«Comillas» “tipográficas” — y guiones-medios",
    "precio: $100 (¡caro!) & envío 50% más lento",
    "Excelente 😀👍 producto",
    "ÉXITO TOTAL, MÁS QUE BUENO",
    "una dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince "
    "dieciséis diecisiete dieciocho diecinueve veinte veintiuno veintidós",
    "texto_con_guion_bajo y/barras\\invertidas",
    "x",
]

PUNT_ING = re.compile(r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]")
idx = {p: i for i, p in enumerate(vocab)}


def ingenuo(t):  # el fragmento 4 del enunciado tal cual (str.lower() + str.split())
    ids = [idx.get(p, 1) for p in PUNT_ING.sub("", t.lower()).split()][:20]
    return ids + [0] * (20 - len(ids))


serv = Vectorizador(RAIZ / "servicio/vocabulario.json")
informe = {}
for nombre, textos in (("X_test", [d["texto"] for d in datos]), ("casos_especiales", ESPECIALES)):
    ref = tv(np.array(textos)).numpy()
    nuestro = np.array([serv.ids(t) for t in textos])
    ing = np.array([ingenuo(t) for t in textos])
    dif_n = [textos[i] for i in np.where((ref != nuestro).any(1))[0]]
    dif_i = [textos[i] for i in np.where((ref != ing).any(1))[0]]
    informe[nombre] = {"n": len(textos), "identicos_servicio": len(textos) - len(dif_n),
                       "identicos_version_ingenua": len(textos) - len(dif_i),
                       "difieren_servicio": dif_n, "difieren_version_ingenua": dif_i}
    print(f"{nombre}: servicio idéntico en {len(textos) - len(dif_n)}/{len(textos)}; "
          f"versión ingenua idéntica en {len(textos) - len(dif_i)}/{len(textos)}")
    for t in dif_i:
        print("   ingenua difiere en:", repr(t))

# Ejemplo legible de un caso límite
for t in ("LLEGÓ RÁPIDO, ¡INCREÍBLE!", "palabra con espacio no separable"):
    print(repr(t), "\n  TF      :", tv(np.array([t])).numpy()[0][:6], "\n  servicio:", serv.ids(t)[:6],
          "\n  ingenua :", ingenuo(t)[:6], "\n  tokens servicio:", serv.tokens(t))

# Archivo para CI: textos + ids esperados calculados por TensorFlow
todos = [d["texto"] for d in datos] + ESPECIALES
esperado = tv(np.array(todos)).numpy().tolist()
json.dump([{"texto": t, "ids": e} for t, e in zip(todos, esperado)],
          open(RAIZ / "servicio/tests/datos/vectorizado_esperado.json", "w", encoding="utf-8"),
          ensure_ascii=False)

# Servicio completo (vectorizador + TFLite con ai-edge-litert) vs modelo Keras base, en todo X_test
from ai_edge_litert.interpreter import Interpreter  # noqa: E402
it = Interpreter(model_path=str(RAIZ / "servicio/modelo/modelo_dr.tflite"), num_threads=1)
it.allocate_tensors()
i_in, i_out = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
CLASES = ["malo", "bueno", "neutro"]
modelo = tf.keras.models.load_model(RAIZ / "modelo_base/modelo_resenas_unidad3.keras")
X_tf = tv(np.array([d["texto"] for d in datos])).numpy()
p_keras = modelo.predict(X_tf, verbose=0)
p_serv = []
for d in datos:
    it.set_tensor(i_in, serv(d["texto"]))
    it.invoke()
    p_serv.append(it.get_tensor(i_out)[0].copy())
p_serv = np.array(p_serv)
y = np.array([CLASES.index(d["clase"]) for d in datos])
informe["servicio_vs_keras"] = {
    "misma_clase_en_todo_X_test": bool((p_serv.argmax(1) == p_keras.argmax(1)).all()),
    "coincidencias": int((p_serv.argmax(1) == p_keras.argmax(1)).sum()), "n": len(datos),
    "accuracy_servicio": float((p_serv.argmax(1) == y).mean()),
    "accuracy_keras": float((p_keras.argmax(1) == y).mean()),
    "max_dif_probabilidad": float(np.abs(p_serv - p_keras).max()),
}
print("Servicio vs Keras:", informe["servicio_vs_keras"])
json.dump(informe, open(RAIZ / "artefactos/verificacion.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
