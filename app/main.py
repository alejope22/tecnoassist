"""Interfaz del chat (Streamlit).

Ejecutar desde la raíz del proyecto:

    .venv\\Scripts\\streamlit run app\\main.py
"""
from __future__ import annotations

import streamlit as st

import config
from chat import responder
from ingest import DOCS_DIR, count_chunks, index_folder, ingest_bytes

st.set_page_config(page_title="TecnoLife Assist", page_icon="💬", layout="centered")

# ------------------------------------------------------------------ sidebar
st.sidebar.title("💬 TecnoLife Assist")

total = count_chunks()
st.sidebar.metric("Fragmentos indexados", total)

st.sidebar.subheader("⚙️ Consulta")
k = st.slider("Fragmentos a recuperar", 2, 10, 5, key="k")

st.sidebar.subheader("📄 Subir documentos")
archivos = st.file_uploader(
    "Formatos: .md, .txt, .pdf", type=["md", "txt", "pdf"], accept_multiple_files=True
)
if st.button("Indexar archivos subidos", disabled=not archivos):
    with st.spinner("Indexando archivos..."):
        for archivo in archivos:
            cantidad = ingest_bytes(archivo.name, archivo.getvalue())
            st.sidebar.write(f"✅ {archivo.name}: {cantidad} fragmentos")
    st.rerun()

if st.sidebar.button("🔄 Reindexar carpeta de ejemplo"):
    with st.spinner(f"Indexando {DOCS_DIR.name}..."):
        resumen = index_folder()
    st.sidebar.success(f"Indexados {sum(resumen.values())} fragmentos")
    st.rerun()

with st.sidebar.expander("ℹ️ Cómo funciona"):
    st.markdown(
        "1. Tus documentos se parten en **fragmentos**.\n"
        "2. Cada fragmento se convierte en un **vector** (significado numérico).\n"
        "3. Al preguntar, se buscan los fragmentos más **parecidos** a tu pregunta.\n"
        "4. La IA responde con esos fragmentos como fuente y **cita los archivos**."
    )

# ------------------------------------------------------------------ estado
if not config.get("AI_API_KEY"):
    st.error(
        "Falta la clave de la API de IA. En local: copiá `.env.example` a "
        "`.env` y pegá tu `AI_API_KEY` adentro (Google Gemini gratis u "
        "OpenAI). En Streamlit Cloud: agregala en Settings → Secrets."
    )
    st.stop()

# ------------------------------------------- auto-index (primer arranque)
# En Streamlit Cloud la bd vectorial (data/chroma) no se sube a git: al estar
# vacía en el primer arranque, se indexa la carpeta de ejemplo automáticamente.
if total == 0 and "index_fallido" not in st.session_state:
    with st.spinner("Primer arranque: indexando la carpeta de ejemplo..."):
        try:
            index_folder()
        except Exception as error:
            st.session_state["index_fallido"] = True
            st.error(f"No se pudo indexar la carpeta de ejemplo: {error}")
            st.stop()
    if count_chunks() == 0:
        st.session_state["index_fallido"] = True  # sin documentos: no reintentar
    st.rerun()

st.title("💬 Consultá tu manual")
st.caption(
    "Preguntá en lenguaje natural sobre políticas, garantías, envíos, "
    "reembolsos o casos ya resueltos."
)

if total == 0:
    st.info(
        "No hay documentos indexados. Usá el botón **🔄 Reindexar carpeta de "
        "ejemplo** en el menú lateral, o subí tus propios archivos."
    )

if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

for mensaje in st.session_state.mensajes:
    with st.chat_message(mensaje["role"]):
        st.markdown(mensaje["content"])
        if mensaje.get("fuentes"):
            st.caption("Fuentes: " + " · ".join(f"`{f}`" for f in mensaje["fuentes"]))

if consulta := st.chat_input("Ej: ¿Cuánto tarda el reembolso cuando el pago fue con tarjeta?"):
    st.session_state.mensajes.append({"role": "user", "content": consulta})
    with st.chat_message("user"):
        st.markdown(consulta)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Buscando en el manual..."):
                historial = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.mensajes[:-1]
                ]
                resultado = responder(consulta, k=st.session_state.k, historial=historial)
            st.markdown(resultado["respuesta"])
            if resultado["fuentes"]:
                st.caption("Fuentes: " + " · ".join(f"`{f}`" for f in resultado["fuentes"]))
            if resultado["fragmentos"]:
                with st.expander("🔎 Ver fragmentos recuperados"):
                    for f in resultado["fragmentos"]:
                        st.markdown(f"**{f['source']}** · distancia `{f['distancia']}`")
                        st.text(f["texto"][:600])
        except Exception as error:  # errores de API, red, clave inválida, etc.
            mensaje = f"{error} {getattr(error, 'body', '')}"
            if "429" in mensaje or "rate_limit" in mensaje.lower():
                if "per day" in mensaje:
                    st.error(
                        "⏳ Se agotó el **cupó diario** del tier gratis (se "
                        "renueva a la medianoche de Pacifico, ~16 h). Para "
                        "seguir ahora, hay que cambiar `AI_CHAT_MODEL` en "
                        "`.env` por otro modelo con más cupo y reiniciar la app."
                    )
                else:
                    st.error(
                        "⏳ Límite de uso **por minuto** del tier gratis "
                        "alcanzado. Esperá ~1 minuto y volvé a preguntar."
                    )
            elif "503" in mensaje or "500" in mensaje or "overloaded" in mensaje.lower():
                st.error("⏳ El servicio de IA está ocupado. Esperá unos segundos y reintentá.")
            else:
                st.error(f"No se pudo generar la respuesta: {error}")
            resultado = None

    if resultado:
        st.session_state.mensajes.append(
            {
                "role": "assistant",
                "content": resultado["respuesta"],
                "fuentes": resultado["fuentes"],
            }
        )
