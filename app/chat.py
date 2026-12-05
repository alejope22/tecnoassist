"""Búsqueda semántica + generación de respuestas con citas de fuentes (RAG).

    responder("¿Cuánto tarda el reembolso con tarjeta?")
      -> busca los fragmentos más parecidos en Chroma
      -> se los pasa a gpt-4o-mini como contexto
      -> devuelve la respuesta + las fuentes citadas
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from openai import OpenAI

import config
from ingest import get_collection

# Configuración del proveedor de IA (OpenAI, Google Gemini u otro compatible).
# config.get lee del entorno (.env en local) o de st.secrets (Streamlit Cloud).
AI_API_KEY = config.get("AI_API_KEY")
AI_BASE_URL = config.get("AI_BASE_URL") or None
CHAT_MODEL = config.get("AI_CHAT_MODEL", "gpt-4o-mini")
TEMPERATURA = 0.2  # baja = respuestas más consistentes y menos inventadas


def _modelo_chat() -> str:
    """Modelo a usar en la próxima respuesta.

    EVAL_CHAT_MODEL (si existe) tiene prioridad: permite correr la evaluación
    con otro modelo —y por lo tanto con su propia cuota diaria— sin tocar la
    configuración de la app.
    """
    return os.getenv("EVAL_CHAT_MODEL") or CHAT_MODEL

_openai: OpenAI | None = None


def _get_openai() -> OpenAI:
    global _openai
    if _openai is None:
        # max_retries bajo a propósito: con cuota diaria del tier gratis,
        # cada reintento consume cupo. Pocos reintentos cubren 503 transitorios
        # sin quemar presupuesto ante un 429 de límite diario.
        _openai = OpenAI(api_key=AI_API_KEY, base_url=AI_BASE_URL, max_retries=2)
    return _openai


# El prompt vive en un archivo aparte (prompts/system.txt) para poder
# iterar el comportamiento del asistente SIN reiniciar la app.
PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "system.txt"


def _prompt_sistema() -> str:
    """Lee el prompt del sistema desde prompts/system.txt."""
    return PROMPT_PATH.read_text(encoding="utf-8")


def buscar(consulta: str, k: int = 5) -> list[dict]:
    """Devuelve los k fragmentos más parecidos a la consulta (ordenados por similitud)."""
    collection = get_collection()
    disponibles = collection.count()
    if disponibles == 0:
        return []
    k = min(k, disponibles)  # no pedir más resultados de los que hay

    res = collection.query(
        query_texts=[consulta],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    fragmentos: list[dict] = []
    for texto, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        fragmentos.append(
            {
                "texto": texto,
                "source": meta.get("source", "desconocido"),
                "titulo": meta.get("titulo", ""),
                "tipo": meta.get("tipo", ""),
                "distancia": round(float(dist), 4),  # cosine: 0 = idéntico, 2 = opuesto
            }
        )
    return fragmentos


def responder(consulta: str, k: int = 5, historial: list[dict] | None = None) -> dict:
    """Respuesta RAG: recupera fragmentos, genera la respuesta y devuelve las fuentes.

    historial: mensajes previos de la conversación (para preguntas de seguimiento).
    """
    fragmentos = buscar(consulta, k=k)
    if not fragmentos:
        return {
            "respuesta": "No hay documentos indexados todavía. Subí el manual o "
            "reindexá la carpeta de ejemplo desde el menú lateral.",
            "fuentes": [],
            "fragmentos": [],
        }

    contexto = "\n\n---\n\n".join(
        f"FUENTE: {f['source']}\n{f['texto']}" for f in fragmentos
    )

    messages: list[dict] = [{"role": "system", "content": _prompt_sistema()}]
    if historial:
        messages += historial[-6:]  # últimas 6 intervenciones: contexto sin gastar tokens
    messages.append(
        {
            "role": "user",
            "content": (
                "Fragmentos recuperados del manual y de los casos resueltos "
                "(buscados por similitud; pueden NO contener la respuesta):\n\n"
                f"{contexto}\n\n---\n\n"
                f"Consulta del usuario: {consulta}"
            ),
        }
    )

    respuesta = (
        _get_openai()
        .chat.completions.create(
            model=_modelo_chat(), messages=messages, temperature=TEMPERATURA
        )
        .choices[0].message.content
        or ""
    )

    # Fuentes = solo los archivos que el modelo CITÓ entre corchetes en su
    # respuesta. Si no citó nada (ej: "no tengo esa información"), no se
    # muestran fuentes: no corresponde atribuirle fuentes a una respuesta
    # que no se apoya en ellas. Se filtran además contra los fragmentos
    # realmente recuperados por si el modelo nombra un archivo inexistente.
    recuperados = {f["source"] for f in fragmentos}
    citados = re.findall(r"\[([^\[\]]+\.md)\]", respuesta)
    fuentes = list(dict.fromkeys(c for c in citados if c in recuperados))
    return {"respuesta": respuesta, "fuentes": fuentes, "fragmentos": fragmentos}
