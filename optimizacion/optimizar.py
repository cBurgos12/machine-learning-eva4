# -*- coding: utf-8 -*-
"""
Evaluación 4 - Machine Learning (TIEL26)
Optimización y medición del clasificador LSTM de la Evaluación 3.

Ejecutar desde la raíz del proyecto:
    python optimizacion/optimizar.py

Genera:
    artefactos/                 todas las variantes del modelo (.tflite, .keras, .onnx)
    artefactos/resultados.json  todas las mediciones (las usa el informe)
    servicio/vocabulario.json   vocabulario del TextVectorization (para el servicio)
    servicio/tests/datos/subconjunto_test.json  subconjunto fijo de X_test para las pruebas de CI
    servicio/tests/datos/x_test.json            X_test completo (texto + clase)
"""
import os

# 1 hilo de CPU para TODAS las mediciones (se fija antes de importar TensorFlow)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import gzip
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

from keras import layers, models
from sklearn.model_selection import train_test_split

RAIZ = Path(__file__).resolve().parents[1]
DATASET = RAIZ / "datos" / "comentarios_productos.csv"
MODELO_BASE = RAIZ / "modelo_base" / "modelo_resenas_unidad3.keras"
ART = RAIZ / "artefactos"
SERV = RAIZ / "servicio"
DATOS_TEST = SERV / "tests" / "datos"
ART.mkdir(exist_ok=True)
DATOS_TEST.mkdir(parents=True, exist_ok=True)

LARGO = 20
N_REP, N_WARMUP = 300, 30          # >= 200 repeticiones, con calentamiento
CLASES = ["malo", "bueno", "neutro"]  # MISMO orden que en la Evaluación 3 (malo=0, bueno=1, neutro=2)

# Criterios de aceptación del enunciado
MAX_CAIDA_PP = 2.0
MAX_P95_MS = 20.0
MAX_FRAC_TAMANO = 0.50

tf.keras.utils.set_random_seed(42)
resultados = {"variantes": {}}


# ---------------------------------------------------------------------
# 0. Equipo usado
# ---------------------------------------------------------------------
def info_equipo():
    cpu = platform.processor() or ""
    try:
        for linea in open("/proc/cpuinfo"):
            if linea.startswith("model name"):
                cpu = linea.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    if not cpu and sys.platform == "darwin":
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                             capture_output=True, text=True).stdout.strip()
    mem_gb = None
    try:
        import psutil
        mem_gb = round(psutil.virtual_memory().total / 1024**3, 1)
    except ImportError:
        try:
            mem_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 1)
        except (ValueError, OSError, AttributeError):
            pass
    import onnxruntime as ort
    return {
        "cpu": cpu, "nucleos_logicos": os.cpu_count(), "memoria_gb": mem_gb,
        "so": f"{platform.system()} {platform.release()}", "python": platform.python_version(),
        "tensorflow": tf.__version__, "onnxruntime": ort.__version__,
        "hilos_usados_en_medicion": 1,
    }


resultados["equipo"] = info_equipo()
print("Equipo:", resultados["equipo"])


# ---------------------------------------------------------------------
# 1. Datos: mismo split, stratify y semilla 42 que la Evaluación 3
# ---------------------------------------------------------------------
df = pd.read_csv(DATASET)
X = df["comentario"].astype(str).to_numpy(dtype=str)
y = df["sentimiento"].map({"malo": 0, "bueno": 1, "neutro": 2}).to_numpy(dtype=np.int32)
X_train_texto, X_test_texto, y_train, y_test = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=42)

# El .keras de la Evaluación 3 no incluye el vectorizador: se reconstruye con el mismo split
vectorizador = layers.TextVectorization(max_tokens=2000, output_mode="int", output_sequence_length=LARGO)
vectorizador.adapt(X_train_texto)
X_train = vectorizador(X_train_texto).numpy().astype(np.int32)
X_test = vectorizador(X_test_texto).numpy().astype(np.int32)

vocab = vectorizador.get_vocabulary()
json.dump(vocab, open(SERV / "vocabulario.json", "w", encoding="utf-8"), ensure_ascii=False)

# Diagnóstico de fuga de datos (observación de la revisión de la Evaluación 3)
set_train = set(X_train_texto)
en_train = np.array([t in set_train for t in X_test_texto])
resultados["datos"] = {
    "filas": int(len(df)), "duplicados_exactos": int(df.duplicated().sum()),
    "n_train": int(len(X_train_texto)), "n_test": int(len(X_test_texto)),
    "test_textos_tambien_en_train": int(en_train.sum()),
    "test_textos_unicos_no_vistos": int((~en_train).sum()),
    "tamano_vocabulario": len(vocab),
}
print("Datos:", resultados["datos"])

# ---------------------------------------------------------------------
# Utilidades de medición
# ---------------------------------------------------------------------
def medir_latencia(fn, n=N_REP, warmup=N_WARMUP):
    """Latencia por comentario: 1 comentario por invocación, tomado de X_test en rotación."""
    for i in range(warmup):
        fn(X_test[i % len(X_test)][None, :])
    t = []
    for i in range(n):
        x = X_test[i % len(X_test)][None, :]
        t0 = time.perf_counter()
        fn(x)
        t.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(t)), float(np.percentile(t, 95))


def kb(ruta):
    return os.path.getsize(ruta) / 1024


def gzip_kb(ruta):
    return len(gzip.compress(open(ruta, "rb").read())) / 1024


def accuracy_de(fn_lote):
    probs = fn_lote(X_test)
    return float((probs.argmax(1) == y_test).mean()), probs


def acc_no_vistos(probs):
    m = ~en_train
    return float((probs.argmax(1)[m] == y_test[m]).mean()) if m.any() else None


def registrar(nombre, acc, ruta, lat, extra=None, probs=None):
    d = {"accuracy": acc, "tamano_kb": kb(ruta), "tamano_gzip_kb": gzip_kb(ruta),
         "latencia_media_ms": lat[0], "latencia_p95_ms": lat[1], "archivo": ruta.name}
    if probs is not None:
        d["accuracy_test_no_visto_en_train"] = acc_no_vistos(probs)
    d.update(extra or {})
    resultados["variantes"][nombre] = d
    print(f"{nombre:38s} acc={acc:.4f} tam={d['tamano_kb']:.1f}KB gz={d['tamano_gzip_kb']:.1f}KB "
          f"media={lat[0]:.3f}ms p95={lat[1]:.3f}ms")


def interprete_tflite(ruta):
    it = tf.lite.Interpreter(model_path=str(ruta), num_threads=1)
    it.allocate_tensors()
    i_in = it.get_input_details()[0]["index"]
    i_out = it.get_output_details()[0]["index"]

    def uno(x):
        it.set_tensor(i_in, x.astype(np.int32))
        it.invoke()
        return it.get_tensor(i_out)

    def lote(Xs):  # el modelo TFLite tiene batch fijo = 1
        return np.vstack([uno(x[None, :]) for x in Xs])
    return uno, lote


def sesion_onnx(ruta):
    import onnxruntime as ort
    op = ort.SessionOptions()
    op.intra_op_num_threads = 1
    op.inter_op_num_threads = 1
    s = ort.InferenceSession(str(ruta), op, providers=["CPUExecutionProvider"])
    nombre = s.get_inputs()[0].name
    return lambda x: s.run(None, {nombre: x.astype(np.int32)})[0]


def a_batch_fijo(m):
    """La LSTM con batch dinámico no se convierte a TFLite: se clona con batch fijo = 1."""
    fijo = models.Sequential([layers.Input(shape=(LARGO,), batch_size=1, dtype="int32"),
                              *[type(l).from_config(l.get_config()) for l in m.layers]])
    fijo.set_weights(m.get_weights())
    return fijo


def a_tflite(m, ruta, optim=None, float16=False):
    conv = tf.lite.TFLiteConverter.from_keras_model(a_batch_fijo(m))
    if optim:
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    if float16:
        conv.target_spec.supported_types = [tf.float16]
    ruta.write_bytes(conv.convert())


def a_onnx(m, ruta):
    import tf2onnx

    @tf.function(input_signature=[tf.TensorSpec((None, LARGO), tf.int32, name="entrada")])
    def f(x):
        return m(x)
    tf2onnx.convert.from_function(f, input_signature=f.input_signature, opset=17, output_path=str(ruta))


def sparsity_real(m):
    mats = [w for w in m.get_weights() if w.ndim >= 2]
    ceros_mat = sum(int((w == 0).sum()) for w in mats)
    total_mat = sum(w.size for w in mats)
    total = sum(w.size for w in m.get_weights())
    ceros = sum(int((w == 0).sum()) for w in m.get_weights())
    return ceros_mat / total_mat, ceros / total


# ---------------------------------------------------------------------
# 2. Línea base (.keras)
# ---------------------------------------------------------------------
modelo = tf.keras.models.load_model(MODELO_BASE)
modelo.summary()
probs_base = modelo.predict(X_test, verbose=0)
acc_base = float((probs_base.argmax(1) == y_test).mean())
lat_base = medir_latencia(lambda x: modelo(x, training=False))
lat_predict = medir_latencia(lambda x: modelo.predict(x, verbose=0), n=200, warmup=20)
f_grafo = tf.function(lambda x: modelo(x, training=False))  # Keras compilado a grafo (sin overhead eager)
lat_grafo = medir_latencia(lambda x: f_grafo(tf.constant(x)))
registrar("Base (.keras)", acc_base, MODELO_BASE, lat_base,
          {"parametros": int(modelo.count_params()),
           "latencia_predict_media_ms": lat_predict[0], "latencia_predict_p95_ms": lat_predict[1],
           "latencia_tf_function_media_ms": lat_grafo[0], "latencia_tf_function_p95_ms": lat_grafo[1]},
          probs_base)
print(f"(model.predict() por comentario: media={lat_predict[0]:.2f}ms p95={lat_predict[1]:.2f}ms)")

# TFLite float32 sin optimizar: referencia justa de tamaño de inferencia
r = ART / "modelo_f32.tflite"
a_tflite(modelo, r)
uno, lote = interprete_tflite(r)
acc, p = accuracy_de(lote)
registrar("TFLite float32 (referencia de tamaño)", acc, r, medir_latencia(uno),
          {"parametros": int(modelo.count_params())}, p)
TAM_REF_KB = kb(r)

# ---------------------------------------------------------------------
# 3a. Cuantificación post-entrenamiento
# ---------------------------------------------------------------------
r = ART / "modelo_dr.tflite"
a_tflite(modelo, r, optim=True)
uno, lote = interprete_tflite(r)
acc, p = accuracy_de(lote)
registrar("TFLite cuantificado (dynamic range int8)", acc, r, medir_latencia(uno),
          {"parametros": int(modelo.count_params())}, p)

r = ART / "modelo_f16.tflite"
a_tflite(modelo, r, optim=True, float16=True)
uno, lote = interprete_tflite(r)
acc, p = accuracy_de(lote)
registrar("TFLite cuantificado (float16)", acc, r, medir_latencia(uno),
          {"parametros": int(modelo.count_params())}, p)

# ---------------------------------------------------------------------
# 3b. Poda por magnitud + fine-tuning
# ---------------------------------------------------------------------
def podar(m, sparsity):
    nuevos, masks = [], []
    for w in m.get_weights():
        if w.ndim >= 2:  # solo matrices (embedding, kernels), no sesgos
            mask = (np.abs(w) > np.quantile(np.abs(w), sparsity)).astype("float32")
        else:
            mask = np.ones_like(w)
        nuevos.append(w * mask)
        masks.append(mask)
    m.set_weights(nuevos)
    return masks


modelos_podados = {}
for nivel in (0.5, 0.8, 0.95):
    tf.keras.utils.set_random_seed(42)
    podado = tf.keras.models.clone_model(modelo)
    podado.set_weights(modelo.get_weights())
    podado.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    masks = podar(podado, nivel)
    acc_sin = float(podado.evaluate(X_test, y_test, verbose=0)[1])
    pct = int(nivel * 100)
    # versión sin fine-tuning (se guarda para la demostración de regresión en CI)
    podado.save(ART / f"podado_{pct}_sin_ft.keras")
    if nivel == 0.95:  # artefacto "malo" para provocar a propósito una falla en CI
        a_tflite(podado, ART / "podado_95_sin_ft_dr.tflite", optim=True)
    for _ in range(3):  # fine-tuning conservando la poda
        podado.fit(X_train, y_train, epochs=1, batch_size=32, verbose=0)
        podado.set_weights([w * mk for w, mk in zip(podado.get_weights(), masks)])
    ruta = ART / f"podado_{pct}.keras"
    podado.save(ruta)
    probs = podado.predict(X_test, verbose=0)
    acc_con = float((probs.argmax(1) == y_test).mean())
    sp_mat, sp_total = sparsity_real(podado)
    # el .keras incluye el estado del optimizador; para comparar justo también se convierte a TFLite f32
    rt = ART / f"podado_{pct}_f32.tflite"
    a_tflite(podado, rt)
    a_onnx(podado, ART / f"podado_{pct}.onnx")
    modelos_podados[pct] = podado
    registrar(f"Podado {pct} % + fine-tuning", acc_con, ruta,
              medir_latencia(lambda x, m=podado: m(x, training=False)),
              {"accuracy_sin_fine_tuning": acc_sin, "sparsity_objetivo": nivel,
               "sparsity_real_matrices": sp_mat, "sparsity_real_total": sp_total,
               "tflite_f32_kb": kb(rt), "tflite_f32_gzip_kb": gzip_kb(rt),
               "parametros": int(podado.count_params()),
               "parametros_no_cero": int(sum((w != 0).sum() for w in podado.get_weights()))},
              probs)
    print(f"   sin fine-tuning={acc_sin:.4f}  sparsity real matrices={sp_mat:.3f} total={sp_total:.3f}")

# Referencia de gzip para el modelo sin podar (para comparar)
resultados["referencias_gzip"] = {
    "base_keras_gzip_kb": gzip_kb(MODELO_BASE),
    "tflite_f32_gzip_kb": gzip_kb(ART / "modelo_f32.tflite"),
}

# ---------------------------------------------------------------------
# 3c. Conversión a ONNX y ONNX Runtime
# ---------------------------------------------------------------------
r = ART / "modelo.onnx"
a_onnx(modelo, r)
ort_run = sesion_onnx(r)
probs_onnx = ort_run(X_test)
acc = float((probs_onnx.argmax(1) == y_test).mean())
misma = bool((probs_onnx.argmax(1) == probs_base.argmax(1)).all())
dif = float(np.abs(probs_onnx - probs_base).max())
registrar("ONNX Runtime (float32)", acc, r, medir_latencia(ort_run),
          {"misma_clase_que_keras_en_todo_X_test": misma, "max_dif_probabilidad": dif,
           "parametros": int(modelo.count_params())}, probs_onnx)
print("   ONNX misma clase que Keras en todo X_test:", misma, " max |dif|:", dif)

# Extra: ONNX + cuantificación dinámica de ONNX Runtime (combina técnicas a y c)
from onnxruntime.quantization import QuantType, quantize_dynamic
rq = ART / "modelo_int8.onnx"
quantize_dynamic(str(r), str(rq), weight_type=QuantType.QInt8)
ort_q = sesion_onnx(rq)
probs_q = ort_q(X_test)
acc = float((probs_q.argmax(1) == y_test).mean())
registrar("ONNX Runtime + cuantificación dinámica int8", acc, rq, medir_latencia(ort_q),
          {"misma_clase_que_keras_en_todo_X_test": bool((probs_q.argmax(1) == probs_base.argmax(1)).all()),
           "max_dif_probabilidad": float(np.abs(probs_q - probs_base).max()),
           "parametros": int(modelo.count_params())}, probs_q)

# ---------------------------------------------------------------------
# 4. Tabla comparativa y criterios de aceptación
# ---------------------------------------------------------------------
for nombre, d in resultados["variantes"].items():
    d["delta_pp"] = (d["accuracy"] - acc_base) * 100
    # Para los podados el artefacto de inferencia comparable es su TFLite f32
    tam_inferencia = d.get("tflite_f32_kb", d["tamano_kb"]) if "Podado" in nombre else d["tamano_kb"]
    if nombre.startswith("Base"):
        tam_inferencia = TAM_REF_KB  # el .keras incluye estado del optimizador (referencia: TFLite f32)
    d["tamano_inferencia_kb"] = tam_inferencia
    d["frac_tamano_vs_ref"] = tam_inferencia / TAM_REF_KB
    d["cumple_calidad"] = d["delta_pp"] >= -MAX_CAIDA_PP
    d["cumple_velocidad"] = d["latencia_p95_ms"] <= MAX_P95_MS
    d["cumple_recursos"] = d["frac_tamano_vs_ref"] <= MAX_FRAC_TAMANO
    d["cumple_3"] = d["cumple_calidad"] and d["cumple_velocidad"] and d["cumple_recursos"]

resultados["referencia_tamano_kb"] = TAM_REF_KB
resultados["criterios"] = {"max_caida_pp": MAX_CAIDA_PP, "max_p95_ms": MAX_P95_MS,
                           "max_frac_tamano": MAX_FRAC_TAMANO}

print("\n" + "=" * 118)
print(f"{'Variante':45s}{'Acc':>8s}{'Δpp':>7s}{'KB':>9s}{'gzipKB':>9s}{'inf.KB':>9s}"
      f"{'media':>8s}{'p95':>8s}  C  V  R")
for nombre, d in resultados["variantes"].items():
    s = lambda b: "✓" if b else "✗"
    print(f"{nombre:45s}{d['accuracy']:8.4f}{d['delta_pp']:7.2f}{d['tamano_kb']:9.1f}"
          f"{d['tamano_gzip_kb']:9.1f}{d['tamano_inferencia_kb']:9.1f}{d['latencia_media_ms']:8.3f}"
          f"{d['latencia_p95_ms']:8.3f}  {s(d['cumple_calidad'])}  {s(d['cumple_velocidad'])}  "
          f"{s(d['cumple_recursos'])}")

# ---------------------------------------------------------------------
# 5. Subconjunto fijo de X_test para CI (textos crudos + etiqueta)
# ---------------------------------------------------------------------
rng = np.random.default_rng(42)
idx = np.sort(rng.choice(len(X_test_texto), size=min(90, len(X_test_texto)), replace=False))
json.dump([{"texto": str(X_test_texto[i]), "clase": CLASES[int(y_test[i])]} for i in idx],
          open(DATOS_TEST / "subconjunto_test.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
# X_test completo (texto + etiqueta) para la verificación del vectorizado en el servicio
json.dump([{"texto": str(t), "clase": CLASES[int(c)]} for t, c in zip(X_test_texto, y_test)],
          open(DATOS_TEST / "x_test.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

json.dump(resultados, open(ART / "resultados.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\nResultados guardados en", ART / "resultados.json")
