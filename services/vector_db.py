from langchain_chroma import Chroma
from services.embeddings import EmbeddingModel


class VectorDB:

    PERSIST_DIRECTORY = "chroma_db"

    @staticmethod
    def create(documents):

        embeddings = EmbeddingModel.load_embeddings()

        db = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            persist_directory=VectorDB.PERSIST_DIRECTORY
        )

        return db

    @staticmethod
    def load():

        embeddings = EmbeddingModel.load_embeddings()

        db = Chroma(
            persist_directory=VectorDB.PERSIST_DIRECTORY,
            embedding_function=embeddings
        )

        return db