from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_documents(data_folder):
    data_path = Path(data_folder)

    all_docs = []

    for file_path in sorted(data_path.glob("*.txt")):
        loader = TextLoader(
            str(file_path),
            encoding="utf-8"
        )

        docs = loader.load()

        for doc in docs:
            doc.metadata["source"] = file_path.name
            doc.metadata["page"] = 1

        all_docs.extend(docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100
    )

    return splitter.split_documents(all_docs)
