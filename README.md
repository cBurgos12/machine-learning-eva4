# Evaluación 4 · Clasificador de comentarios en producción

Lleva el LSTM de la Evaluación 3 (bueno / malo / neutro) a un servicio liviano.
Variante en producción: **TFLite con cuantificación dynamic range (int8)**, servida con
`ai-edge-litert` + FastAPI, **sin TensorFlow** en el servidor.

```
datos/                      dataset de la Evaluación 3 (sin modificar)
modelo_base/                modelo .keras de la Evaluación 3 (sin reentrenar)
optimizacion/optimizar.py   línea base + cuantificación + poda + ONNX + tabla comparativa
optimizacion/verificar_vectorizado.py   vectorizado del servicio == TextVectorization
artefactos/                 todas las variantes y resultados.json (mediciones)
servicio/                   app.py, vectorizador.py, vocabulario.json, modelo/, tests/
.github/workflows/ci.yml    pruebas automáticas en cada push
evidencia/                  salidas de las ejecuciones (servicio y pytest)
```

## 1. Reproducir las mediciones (requiere TensorFlow)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r optimizacion/requirements.txt
python optimizacion/optimizar.py            # ~3-5 min, escribe artefactos/resultados.json
python optimizacion/verificar_vectorizado.py
cp artefactos/modelo_dr.tflite servicio/modelo/   # (Windows: copy) si se regeneró el modelo
```

## 2. Ejecutar el servicio en modo local (sin TensorFlow)

```bash
cd servicio
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

Probar (también en http://127.0.0.1:8000/docs):

```bash
curl http://127.0.0.1:8000/salud
curl -X POST http://127.0.0.1:8000/clasificar -H "Content-Type: application/json" \
     -d '{"texto": "El notebook es bueno, pero esperaba algo mejor"}'
```

Respuesta: `{"clase": "neutro", "probabilidades": {"malo": ..., "bueno": ..., "neutro": ...}, ...}`.
Texto vacío o solo espacios → HTTP 422 con el motivo.

## 3. Pruebas automáticas

```bash
cd servicio && pytest -q
```

Para provocar a propósito una regresión (demostración de CI): reemplazar
`servicio/modelo/modelo_dr.tflite` por `artefactos/podado_95_sin_ft_dr.tflite`
(con el mismo nombre), hacer commit y push. La prueba de accuracy falla (≈29 %).
Localmente: `MODELO_PATH=../artefactos/podado_95_sin_ft_dr.tflite pytest -q`.

## Volver a una versión anterior

Cada respuesta incluye `version_modelo` (hash del archivo). Para volver atrás:
`git revert <commit>` (o desplegar el tag anterior) y reiniciar el servicio.
