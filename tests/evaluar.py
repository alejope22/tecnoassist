"""Evaluación del chat contra las preguntas de tests/preguntas_eval.csv.

Para cada pregunta:
  1. genera la respuesta con RAG (mismo camino que la app),
  2. muestra la respuesta junto a la esperada,
  3. usa el propio modelo como juez para decir si la respuesta es correcta.

Uso (desde la raíz del proyecto):

    .venv\\Scripts\\python tests\\evaluar.py
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

# Salida UTF-8 para que las tildes se lean bien en Windows
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "app"))  # para poder importar chat/ingest

from dotenv import load_dotenv

load_dotenv(BASE_DIR / ".env")

from chat import responder  # noqa: E402
from openai import OpenAI  # noqa: E402

JUDGE_PROMPT = """\
Sos un evaluador de respuestas. Compará la RESPUESTA DEL SISTEMA con la
RESPUESTA ESPERADA del dueño del negocio.

Respondé exactamente con una de estas palabras:
- SI   -> la respuesta incluye lo esencial de la esperada (plazos, cifras,
          decisiones correctas) y no contradice lo esperado.
- NO   -> falta lo esencial o contradice lo esperado.

No tengas en cuenta el estilo, solo la corrección del contenido.
"""


def juzgar(consulta: str, respuesta: str, esperada: str) -> str:
    """Pide al modelo que diga SI/NO si la respuesta cubre la esperada."""
    client = OpenAI(
        api_key=os.getenv("AI_API_KEY"),
        base_url=os.getenv("AI_BASE_URL") or None,
        max_retries=2,
    )
    modelo = os.getenv("EVAL_CHAT_MODEL") or os.getenv("AI_CHAT_MODEL", "gpt-4o-mini")
    try:
        r = client.chat.completions.create(
            model=modelo,
            messages=[
                {"role": "system", "content": JUDGE_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Consulta: {consulta}\n\n"
                        f"RESPUESTA DEL SISTEMA:\n{respuesta}\n\n"
                        f"RESPUESTA ESPERADA:\n{esperada}"
                    ),
                },
            ],
            temperature=0,
        )
        veredicto = (r.choices[0].message.content or "").strip().upper()
        if "SI" in veredicto and "NO" not in veredicto:
            return "SI"
        if "NO" in veredicto:
            return "NO"
        return "?"
    except Exception as error:  # el juicio es auxiliar: no frenar la evaluación
        return f"? ({type(error).__name__})"


def main() -> None:
    csv_path = BASE_DIR / "tests" / "preguntas_eval.csv"
    with csv_path.open(encoding="utf-8", newline="") as archivo:
        filas = list(csv.DictReader(archivo))

    modelo_eval = os.getenv("EVAL_CHAT_MODEL") or os.getenv("AI_CHAT_MODEL")
    print(f"Evaluando {len(filas)} preguntas con el modelo {modelo_eval}...\n")

    resultados: list[tuple[str, str]] = []
    for fila in filas:
        consulta = fila["pregunta"]
        try:
            res = responder(consulta, k=5)
        except Exception as error:
            # un error transitorio (503/429 del tier gratis) no debe frenar
            # la evaluación completa: se registra y se sigue con la siguiente
            print("=" * 78)
            print(f"[P{fila['id']}] {consulta}")
            print(f"  ERROR    : {type(error).__name__}: {str(error)[:200]}")
            resultados.append((fila["id"], "ERROR"))
            continue
        veredicto = juzgar(consulta, res["respuesta"], fila["respuesta_esperada"])
        resultados.append((fila["id"], veredicto))

        print("=" * 78)
        print(f"[P{fila['id']}] {consulta}")
        print(f"  RESPUESTA : {res['respuesta']}")
        print(f"  ESPERADA  : {fila['respuesta_esperada']}")
        print(f"  FUENTES   : {', '.join(res['fuentes'])}")
        print(f"  JUEZ      : {veredicto}")

    print("=" * 78)
    ok = sum(1 for _, v in resultados if v == "SI")
    print(f"RESULTADO: {ok}/{len(resultados)} correctas según el juez")
    for ident, veredicto in resultados:
        marca = "OK " if veredicto == "SI" else "REV"
        print(f"  [{marca}] P{ident}: {veredicto}")


if __name__ == "__main__":
    main()
