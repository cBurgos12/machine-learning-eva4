# -*- coding: utf-8 -*-
"""Réplica exacta de keras.layers.TextVectorization (configuración de la Evaluación 3) SIN TensorFlow.

TextVectorization(max_tokens=2000, output_mode='int', output_sequence_length=20) usa por defecto:
  1. standardize='lower_and_strip_punctuation':
       tf.strings.lower(x)  -> OJO: sin encoding, solo pasa a minúscula las letras ASCII A-Z.
                               'LLEGÓ' queda 'llegÓ' (la Ó no cambia). str.lower() de Python
                               daría 'llegó' y generaría un id distinto al del entrenamiento.
       regex_replace(x, r'[!"#$%&()\\*\\+,-\\./:;<=>?@\\[\\\\\\]^_`{|}~\\']', '')
                            -> solo puntuación ASCII; '¿', '¡', '«', '»', '“', '”' NO se eliminan.
  2. split='whitespace': tf.strings.split(x) -> separa solo por espacios ASCII
       (' ', \\t, \\n, \\r, \\v, \\f); un espacio no separable (\\xa0) NO separa palabras.
  3. Busca cada palabra en el vocabulario (índice 0 = relleno '', 1 = '[UNK]'),
     trunca a 20 palabras y rellena con 0 al final.
"""
import json
import re

import numpy as np

LARGO = 20
_MAYUS_ASCII = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
_PUNTUACION = re.compile(r'[!"#$%&()\*\+,\-\./:;<=>?@\[\\\]^_`{|}~\']')
_ESPACIOS_ASCII = re.compile(r"[ \t\n\r\x0b\x0c]+")


class Vectorizador:
    def __init__(self, ruta_vocabulario, largo=LARGO):
        with open(ruta_vocabulario, encoding="utf-8") as f:
            vocab = json.load(f)
        if vocab[:2] != ["", "[UNK]"]:
            raise ValueError("El vocabulario debe partir con '' (relleno) y '[UNK]' (get_vocabulary()).")
        self.indice = {palabra: i for i, palabra in enumerate(vocab)}
        self.largo = largo
        self.tamano = len(vocab)

    @staticmethod
    def estandarizar(texto: str) -> str:
        return _PUNTUACION.sub("", texto.translate(_MAYUS_ASCII))

    def tokens(self, texto: str):
        return [t for t in _ESPACIOS_ASCII.split(self.estandarizar(texto)) if t]

    def ids(self, texto: str):
        ids = [self.indice.get(t, 1) for t in self.tokens(texto)][: self.largo]
        return ids + [0] * (self.largo - len(ids))

    def __call__(self, texto: str) -> np.ndarray:
        return np.array([self.ids(texto)], dtype=np.int32)
