"""Ingesta de documentos: texto -> fragmentos -> embeddings -> Chroma.

Indexa la carpeta de ejemplo (data/docs) ejecutando desde la raíz:

    .venv\\Scripts\\python app\\ingest.py

Flujo:
    1. Leer archivo (.md / .txt / .pdf)
    2. Partirlo en fragmentos ("chunks") de ~1000 caracteres
    3. Convertir cada fragmento en un vector con la API de OpenAI
    4. Guardar los vectores en la bd vectorial Chroma (data/chroma)
"""
from __future__ import annotations

import io
import re
import uuid
from pathlib import Path

import chromadb
from openai import OpenAI

import config
from config import BASE_DIR

DOCS_DIR = BASE_DIR / "data" / "docs"
CHROMA_DIR = BASE_DIR / "data" / "chroma"
COLLECTION_NAME = "documentos"

# Configuración del proveedor de IA (funciona con OpenAI, Google Gemini u otro
# proveedor compatible con el SDK de OpenAI: ver .env.example).
# config.get lee del entorno (.env en local) o de st.secrets (Streamlit Cloud).
AI_API_KEY = config.get("AI_API_KEY")
AI_BASE_URL = config.get("AI_BASE_URL") or None
EMBED_MODEL = config.get("AI_EMBED_MODEL", "text-embedding-3-small")
SUFFIXES = {".txt", ".md", ".markdown", ".pdf"}

# Cliente perezoso: solo se instancia cuando se usa (así la app puede arrancar
# aunque todavía no haya clave configurada).
_openai: OpenAI | None = None


def _get_openai() -> OpenAI:
    global _openai
    if _openai is None:
        # pocos reintentos: cubrir 503 transitorios sin quemar cuota diaria
        _openai = OpenAI(api_key=AI_API_KEY, base_url=AI_BASE_URL, max_retries=2)
    return _openai


# --------------------------------------------------------------- embeddings
def _embed_lotes(
    texts: list[str], batch: int = 100, model: str | None = None
) -> list[list[float]]:
    """Pide embeddings a OpenAI en lotes (la API acepta hasta 2048 por request)."""
    embeddings: list[list[float]] = []
    client = _get_openai()
    model = model or EMBED_MODEL
    for i in range(0, len(texts), batch):
        resp = client.embeddings.create(model=model, input=texts[i : i + batch])
        embeddings.extend(item.embedding for item in resp.data)
    return embeddings


class OpenAIEmbedder(chromadb.EmbeddingFunction):
    """Función de embeddings que Chroma usa tanto al indexar como al consultar."""

    def __init__(self, model: str | None = None) -> None:
        self.model = model or EMBED_MODEL

    def __call__(self, input):  # noqa: A002 - nombre fijo que exige la API de Chroma
        return _embed_lotes(list(input), model=self.model)

    @staticmethod
    def name() -> str:
        return "openai-mvp"


EMBEDDER = OpenAIEmbedder()


# --------------------------------------------------------------- fragmentos
def chunk_text(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    """Parte el texto en fragmentos de ~size caracteres con solape de overlap.

    Estrategia simple y suficiente para el MVP:
      1) separar por párrafos (líneas en blanco);
      2) los párrafos que exceden size se parten con ventana deslizante;
      3) juntar párrafos consecutivos hasta llegar a size.
    """
    text = re.sub(r"[ \t]+\n", "\n", text).strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    units: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) <= size:
            units.append(paragraph)
            continue
        step = max(size - overlap, 1)  # ventana deslizante para párrafos largos
        for start in range(0, len(paragraph), step):
            piece = paragraph[start : start + size].strip()
            if piece:
                units.append(piece)

    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
        elif len(current) + len(unit) + 2 <= size:
            current = f"{current}\n\n{unit}"
        else:
            chunks.append(current)
            current = unit
    if current:
        chunks.append(current)
    return chunks


# ------------------------------------------------------------ extracción IO
def extract_text(data: bytes, filename: str) -> str:
    """Extrae texto plano desde los bytes de un archivo .md / .txt / .pdf."""
    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".md", ".markdown"}:
        return data.decode("utf-8", errors="replace")
    if suffix == ".pdf":
        from pypdf import PdfReader  # import tardío: solo se usa si hay PDFs

        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    raise ValueError(f"Formato no soportado: {filename} (use .md, .txt o .pdf)")


def _build_metadata(text: str, source: str) -> dict:
    """Metadatos guardados junto a cada fragmento (para citar la fuente)."""
    first_line = text.strip().splitlines()[0] if text.strip() else ""
    titulo = re.sub(r"^#+\s*", "", first_line).strip() or Path(source).stem
    bajo = source.lower()
    tipo = "informe" if bajo.startswith("caso") or "informe" in bajo else "manual"
    return {"source": source, "titulo": titulo, "tipo": tipo}


# --------------------------------------------------------------- ingesta
def get_collection() -> chromadb.Collection:
    """Abre (o crea) la colección de la bd vectorial en data/chroma."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        COLLECTION_NAME,
        embedding_function=EMBEDDER,
        metadata={"hnsw:space": "cosine"},
    )


def ingest_text(text: str, source: str) -> int:
    """Indexa un documento. Reemplaza lo que hubiera con el mismo nombre.

    Devuelve la cantidad de fragmentos indexados.
    """
    collection = get_collection()
    collection.delete(where={"source": source})  # evita duplicados al reindexar
    chunks = chunk_text(text)
    if not chunks:
        return 0
    meta = _build_metadata(text, source)
    collection.add(
        ids=[uuid.uuid4().hex for _ in chunks],
        documents=chunks,
        metadatas=[{**meta, "parte": i} for i in range(len(chunks))],
    )
    return len(chunks)


def ingest_bytes(filename: str, data: bytes) -> int:
    """Indexa un archivo recibido en memoria (subida desde la app)."""
    return ingest_text(extract_text(data, filename), filename)


def ingest_file(path: Path) -> int:
    """Indexa un archivo leído del disco."""
    return ingest_bytes(path.name, path.read_bytes())


def index_folder(folder: Path = DOCS_DIR) -> dict[str, int]:
    """Indexa todos los archivos soportados de una carpeta (recursivo)."""
    resultado: dict[str, int] = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUFFIXES:
            resultado[path.name] = ingest_file(path)
    return resultado


def count_chunks() -> int:
    """Cantidad total de fragmentos indexados."""
    return get_collection().count()


if __name__ == "__main__":
    print(f"Indexando: {DOCS_DIR}")
    resumen = index_folder()
    for nombre, cantidad in resumen.items():
        print(f"  - {nombre}: {cantidad} fragmentos")
    print(f"Total: {count_chunks()} fragmentos guardados en {CHROMA_DIR}")
