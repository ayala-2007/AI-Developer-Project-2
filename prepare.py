"""Load the docs, split them, embed and store them, then extract structured items."""

from pathlib import Path

from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter

import config
from extract import extract_all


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
                exclude_hidden=False,  # .claude and .grok are hidden folders
                required_exts=[".md", ".mdc"],
            ).load_data()
            for doc in docs:
                file_path = Path(doc.metadata["file_path"]).resolve()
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


def split_to_nodes(documents):
    sections = MarkdownNodeParser().get_nodes_from_documents(documents)
    for node in sections:
        first_line = node.get_content().strip().splitlines()[:1]
        node.metadata["title"] = first_line[0].lstrip("# ") if first_line else ""
    sections = [n for n in sections if len(n.get_content().strip().splitlines()) > 1]
    return SentenceSplitter(chunk_size=500, chunk_overlap=50)(sections)


def main():
    documents = load_documents()
    if not documents:
        raise SystemExit(f"לא נמצאו קבצים. לבדוק את PROJECT_DIR: {config.PROJECT_DIR}")
    nodes = split_to_nodes(documents)
    print(f"נוצרו {len(nodes)} chunks")

    embed_model = config.get_embed_model("search_document")

    if config.VECTOR_STORE == "pinecone":
        save_to_pinecone(nodes, embed_model)
    else:
        save_locally(nodes, embed_model)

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
        vector_store.clear()
    except NotFoundError:
        pass

    VectorStoreIndex(
        nodes=nodes,
        storage_context=StorageContext.from_defaults(vector_store=vector_store),
        embed_model=embed_model,
        show_progress=True,
    )
    print("הסתיים: הנתונים נשמרו ב-Pinecone")


if __name__ == "__main__":
    main()
