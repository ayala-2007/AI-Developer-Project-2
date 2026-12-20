"""הגדרות שמשותפות ל-prepare.py ול-agent.py."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from netfree_unstrict_ssl import unstrict_ssl  # כמו ב-Starter, עבור NetFree

unstrict_ssl()

from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.llms.cohere import Cohere

PROJECT_DIR = Path(os.getenv("PROJECT_DIR", "../keyboard-piano")).resolve()

# לכל כלי: התיקיות שבהן הוא שומר את קבצי התיעוד
SOURCES = {
    "claude_code": [".claude/docs"],
    "cursor": [".cursor/notes", ".cursor/rules"],
    "grok": [".grok/docs"],
}

# local = שמירה בתיקיית storage במחשב, pinecone = שמירה ב-Pinecone
VECTOR_STORE = os.getenv("VECTOR_STORE", "local").strip().lower()
STORAGE_DIR = Path(__file__).parent / "storage"

INDEX_NAME = "md-rag"
NAMESPACE = "keyboard-piano"
EMBED_MODEL = "embed-multilingual-v3.0"  # תומך בעברית
EMBED_DIM = 1024  # מספר הממדים של המודל הזה
LLM_MODEL = "command-a-03-2025"


def require_key(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise SystemExit(f"חסר {name} בקובץ .env")
    return value


def get_embed_model(input_type: str) -> CohereEmbedding:
    """search_document למסמכים, search_query לשאלות."""
    return CohereEmbedding(
        api_key=require_key("COHERE_API_KEY"),
        model_name=EMBED_MODEL,
        input_type=input_type,
    )


def get_llm(temperature: float = 0.1) -> Cohere:
    return Cohere(
        api_key=require_key("COHERE_API_KEY"),
        model=LLM_MODEL,
        temperature=temperature,
    )


def get_pinecone_index():
    """מתחבר לאינדקס, ויוצר אותו אם הוא עדיין לא קיים."""
    from pinecone import Pinecone, ServerlessSpec

    pc = Pinecone(api_key=require_key("PINECONE_API_KEY"))
    if not pc.has_index(INDEX_NAME):
        print(f"יוצר אינדקס חדש ב-Pinecone: {INDEX_NAME}")
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    return pc.Index(INDEX_NAME)


def get_vector_store():
    from llama_index.vector_stores.pinecone import PineconeVectorStore

    return PineconeVectorStore(
        pinecone_index=get_pinecone_index(), namespace=NAMESPACE
    )
