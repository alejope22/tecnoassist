"""Configuración central del proveedor de IA.

Orden de prioridad:
  1. Variables de entorno (.env en local; en Streamlit Cloud los Secrets
     también suelen exponerse como variables de entorno).
  2. st.secrets (respaldo: la UI de Streamlit Cloud → Settings → Secrets).

En la nube NO existe el archivo .env (y nunca debe subirse a git): ahí la
clave vive en los Secrets de la app.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")  # local: carga .env; en la nube no existe (no-op)


def get(key: str, default: str | None = None) -> str | None:
    """Lee una variable de configuración desde el entorno o desde st.secrets."""
    valor = os.getenv(key)
    if valor:
        return valor
    try:
        # import tardío: ingest.py también corre por línea de comandos sin app
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        # Sin app de Streamlit corriendo o sin archivo de secretos: no hay nada
        pass
    return default
