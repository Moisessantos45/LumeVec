import base64
import json
import unicodedata
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


ENTRADA = Path("lume.json")
SALIDA = Path("vectores_export.json")

MODELO = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)


def limpiar(valor):
    if valor is None:
        return ""

    texto = unicodedata.normalize("NFC", str(valor))
    return " ".join(texto.split())

def crear_texto(canciones):
    campos = (
        ("titulo", "Título"),
        ("artista", "Artista"),
        ("album", "Álbum"),
        ("genero", "Género"),
        ("compositor", "Compositor"),
    )

    partes = []

    for campo, etiqueta in campos:
        valores = dict.fromkeys(
            valor
            for cancion in canciones
            if (valor := limpiar(cancion.get(campo)))
        )
        if valores:
            partes.append(f"{etiqueta}: {'; '.join(valores)}")

    return " | ".join(partes)


def main():
    with ENTRADA.open("r", encoding="utf-8") as f:
        canciones = json.load(f)

    if not isinstance(canciones, list) or not canciones:
        raise ValueError(
            "lume.json debe contener una lista no vacía de canciones."
        )

    canciones_por_id = {}
    ids_duplicados = set()

    for posicion, cancion in enumerate(canciones):
        if not isinstance(cancion, dict):
            raise ValueError(
                f"El elemento {posicion} no es un objeto."
            )

        cancion_id = limpiar(cancion.get("id"))

        if not cancion_id:
            raise ValueError(
                f"Falta el ID en el elemento {posicion}."
            )

        if not crear_texto([cancion]):
            raise ValueError(
                f"La canción {cancion_id} no tiene metadatos útiles."
            )

        if cancion_id in canciones_por_id:
            ids_duplicados.add(cancion_id)
        canciones_por_id.setdefault(cancion_id, []).append(cancion)

    ids = list(canciones_por_id)
    textos = [
        crear_texto(grupo)
        for grupo in canciones_por_id.values()
    ]

    if ids_duplicados:
        print(
            f"IDs duplicados agrupados: {len(ids_duplicados)} "
            "(se genera un vector por ID)"
        )

    model = SentenceTransformer(MODELO)

    embeddings = model.encode(
        textos,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    embeddings = np.asarray(embeddings, dtype="<f4")

    if not np.isfinite(embeddings).all():
        raise ValueError("Se generaron vectores con valores inválidos.")

    items = [
        {
            "id": cancion_id,
            "vector_b64": base64.b64encode(
                vector.tobytes()
            ).decode("ascii"),
        }
        for cancion_id, vector in zip(ids, embeddings)
    ]

    exportacion = {
        "version": 1,
        "modelo": MODELO,
        "dimension": int(embeddings.shape[1]),
        "dtype": "float32",
        "byte_order": "little",
        "normalizado": True,
        "items": items,
    }

    with SALIDA.open("w", encoding="utf-8") as f:
        json.dump(
            exportacion,
            f,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    print(f"Exportados: {len(items)} vectores")
    print(f"Dimensión: {exportacion['dimension']}")
    print(f"Tamaño: {SALIDA.stat().st_size / 1_000_000:.2f} MB")


if __name__ == "__main__":
    main()

