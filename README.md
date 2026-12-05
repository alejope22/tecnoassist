# TecnoLife Assist — MVP de chat IA con RAG

Aplicación de Business Intelligence para negocios: un chat IA donde consultar el
manual de la empresa y los informes de casos resueltos **en lenguaje natural**.

Patrón utilizado: **RAG** (Retrieval-Augmented Generation).

```
documentos → fragmentos (chunks) → embeddings → bd vectorial (Chroma)
                                                    ↓
usuario pregunta → búsqueda semántica → contexto + modelo de IA → respuesta con fuentes
```

## Estado del proyecto

- [x] **Fase 1:** entorno (Python 3.12) + datos de prueba (negocio ficticio TecnoLife Store)
- [x] **Fase 2:** pipeline de ingesta (subida → chunks → embeddings → Chroma)
- [x] **Fase 3:** chat con búsqueda semántica y respuestas citadas
- [x] **Fase 4:** evaluación con preguntas de test → **7/7 según el juez** (`tests/evaluar.py`)
- [ ] **Fase 5:** deploy (Streamlit Cloud)

## Estructura

```
├── app/                  # código de la aplicación
│   ├── config.py         #   configuración (.env en local / Secrets en la nube)
│   ├── ingest.py         #   subida → chunks → Chroma
│   ├── chat.py           #   búsqueda + generación con citas
│   ├── prompts/
│   │   └── system.txt    #   prompt del asistente (iterable sin reiniciar)
│   └── main.py           #   interfaz Streamlit
├── data/
│   ├── docs/             #   manual e informes de casos (fase 1, ficticios)
│   │   └── informes/     #   8 casos resueltos
│   └── chroma/           #   base de datos vectorial (generada, no se sube a git)
├── tests/
│   ├── preguntas_eval.csv  # preguntas de validación del chat
│   └── evaluar.py        #   evaluación automática con juez (fase 4)
├── .streamlit/config.toml
├── .env.example          # plantilla de configuración (copiar a .env)
├── requirements.txt
└── README.md
```

## Datos de prueba (Fase 1)

Negocio ficticio **TecnoLife Store** (tienda online de electrónica):

- `data/docs/manual_atencion_al_cliente.md` — manual con políticas concretas (plazos, garantía, envíos, reembolsos, escalamiento)
- `data/docs/informes/caso_00X_*.md` — 8 informes de casos resueltos
- `tests/preguntas_eval.csv` — 7 preguntas de test con respuesta esperada y fuente

## Requisitos

- Python 3.12
- Una clave de API de IA:
  - **Google Gemini (gratis)** → https://aistudio.google.com/apikey
  - OpenAI (de pago, centavos) → https://platform.openai.com/api-keys

## Cómo correr en local

```powershell
# 1. Crear entorno e instalar dependencias (una sola vez)
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt

# 2. Configurar la clave de IA (gratis con Google Gemini)
copy .env.example .env   # y pegar tu AI_API_KEY adentro

# 3. Indexar los documentos de ejemplo (25 fragmentos)
.\.venv\Scripts\python app\ingest.py

# 4. Correr la app → http://localhost:8501
.\.venv\Scripts\streamlit run app\main.py

# (Opcional) Evaluación automática de las 7 preguntas de test
.\.venv\Scripts\python tests\evaluar.py
```

## Despliegue en Streamlit Cloud (gratis)

1. **Subir el código a GitHub** (el `.gitignore` excluye `.env`, `.venv/` y
   `data/chroma/` — nunca se sube la clave ni la bd generada).
2. Entrar a https://share.streamlit.io → *Create app* → elegir el repo y el
   archivo `app/main.py` (Python 3.12).
3. **Settings → Secrets** y pegar la configuración del proveedor:

   ```toml
   AI_API_KEY = "AQ..."
   AI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
   AI_CHAT_MODEL = "gemini-3.5-flash-lite"
   AI_EMBED_MODEL = "gemini-embedding-001"
   ```

Notas:

- La bd vectorial no se sube a git: en el **primer arranque** la app indexa
  sola la carpeta `data/docs/` (≈9 llamadas de embeddings).
- En la nube NO existe `.env`: la configuración vive en los Secrets, que
  Streamlit expone como variables de entorno.
