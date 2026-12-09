# -*- coding: utf-8 -*-
"""Memoria (RSS máxima) y tiempo de arranque de cada runtime, cada uno en un proceso nuevo.
Ejecutar desde la raíz:  python optimizacion/medir_memoria.py
"""
import json, subprocess, sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
CODIGO = {
 "TFLite dynamic range (ai-edge-litert)": f"""
from ai_edge_litert.interpreter import Interpreter
it=Interpreter(model_path=r'{R/'artefactos/modelo_dr.tflite'}',num_threads=1); it.allocate_tensors()
it.set_tensor(it.get_input_details()[0]['index'],np.zeros((1,20),np.int32)); it.invoke()""",
 "ONNX int8 (onnxruntime)": f"""
import onnxruntime as ort
so=ort.SessionOptions(); so.intra_op_num_threads=1
s=ort.InferenceSession(r'{R/'artefactos/modelo_int8.onnx'}',so,providers=['CPUExecutionProvider'])
s.run(None,{{'entrada':np.zeros((1,20),np.int32)}})""",
 "Keras .keras (TensorFlow)": f"""
import os; os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import tensorflow as tf
m=tf.keras.models.load_model(r'{R/'modelo_base/modelo_resenas_unidad3.keras'}'); m(np.zeros((1,20),np.int32))""",
}
PLANTILLA = """
import time,resource,sys; t0=time.perf_counter(); import numpy as np
{c}
rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
rss = rss/1024/1024 if sys.platform=='darwin' else rss/1024
print(round(time.perf_counter()-t0,2), round(rss,1))
"""
res = {}
for nombre, c in CODIGO.items():
    out = subprocess.run([sys.executable, "-c", PLANTILLA.format(c=c)], capture_output=True, text=True).stdout.split()
    res[nombre] = {"arranque_s": float(out[-2]), "rss_mb": float(out[-1])}
    print(f"{nombre:40s} arranque={out[-2]} s  RSS={out[-1]} MB")
json.dump(res, open(R / "artefactos/memoria.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
