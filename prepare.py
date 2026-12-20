"""חלק ראשון - הכנת הנתונים. מריצים מחדש בכל פעם שקבצי התיעוד משתנים.

השלבים: קריאת הקבצים -> חיתוך לקטעים -> הפיכה למספרים (embedding) -> שמירה
ב-Pinecone. בסוף גם נבנית טבלת הפריטים של שלב ג' (extract.py).

למה חותכים לקטעים? כי embedding אחד לקובץ שלם מערבב הרבה נושאים, והחיפוש יוצא
לא מדויק. קטע קצר עם נושא אחד קל יותר להתאים לשאלה.
"""
from pathlib import Path

from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter

import config
from extract import extract_all


# 1. Loading - טעינת הקבצים של כל כלי
def load_documents():
    documents = []
    for tool, folders in config.SOURCES.items():
        count = 0
        for folder in folders:
            path = config.PROJECT_DIR / folder
            if not path.is_dir() or not any(
                f.suffix in (".md", ".mdc") for f in path.rglob("*")
            ):
                continue
            docs = SimpleDirectoryReader(
                input_dir=str(path),
                recursive=True,
                exclude_hidden=False,  # בלי זה .claude ו-.cursor מדולגות
                required_exts=[".md", ".mdc"],
            ).load_data()
            for doc in docs:
                file_path = Path(doc.metadata["file_path"]).resolve()
                # ה-metadata שנשמר עם כל chunk
                doc.metadata = {
                    "tool": tool,
                    "file_name": file_path.name,
                    "file_path": file_path.relative_to(config.PROJECT_DIR).as_posix(),
                    "last_modified": doc.metadata.get("last_modified_date", ""),
                }
            documents += docs
            count += len(docs)
        print(f"{tool}: נטענו {count} קבצים")
    return documents


# 2. Chunking - קודם לפי כותרות, ואז פיצול של קטעים ארוכים
def split_to_nodes(documents):
    sections = MarkdownNodeParser().get_nodes_from_documents(documents)
    for node in sections:
        first_line = node.get_content().strip().splitlines()[:1]
        node.metadata["title"] = first_line[0].lstrip("# ") if first_line else ""
    # קטע שיש בו רק כותרת לא מוסיף מידע
    sections = [n for n in sections if len(n.get_content().strip().splitlines()) > 1]
    # chunk_overlap: סוף של קטע חוזר בתחילת הבא, כדי שמשפט לא ייחתך מההקשר שלו
    return SentenceSplitter(chunk_size=500, chunk_overlap=50)(sections)


def main():
    documents = load_documents()
    if not documents:
        raise SystemExit(f"לא נמצאו קבצים. לבדוק את PROJECT_DIR: {config.PROJECT_DIR}")
    nodes = split_to_nodes(documents)
    print(f"נוצרו {len(nodes)} chunks")

    # 3+4. Embedding ו-VectorStoreIndex
    # search_document: כך Cohere יודע שהטקסט הוא מסמך. לשאלות משתמשים ב-search_query
    embed_model = config.get_embed_model("search_document")

    if config.VECTOR_STORE == "pinecone":
        save_to_pinecone(nodes, embed_model)
    else:
        save_locally(nodes, embed_model)

    # שלב ג' - חילוץ נתונים מובנים
    extract_all()


def save_locally(nodes, embed_model):
    index = VectorStoreIndex(nodes=nodes, embed_model=embed_model, show_progress=True)
    index.storage_context.persist(persist_dir=str(config.STORAGE_DIR))
    print("הסתיים: הנתונים נשמרו בתיקייה storage")


# 5. Pinecone
def save_to_pinecone(nodes, embed_model):
    from pinecone.errors import NotFoundError

    vector_store = config.get_vector_store()
    try:
        vector_store.clear()  # ניקוי הגרסה הקודמת, כדי שלא יישארו כפילויות
    except NotFoundError:
        pass  # בהרצה הראשונה ה-namespace עדיין לא קיים

    VectorStoreIndex(
        nodes=nodes,
        storage_context=StorageContext.from_defaults(vector_store=vector_store),
        embed_model=embed_model,
        show_progress=True,
    )
    print("הסתיים: הנתונים נשמרו ב-Pinecone")


if __name__ == "__main__":
    main()
