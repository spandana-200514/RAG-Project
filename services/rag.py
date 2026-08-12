from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

from prompts.prompt import RAG_PROMPT
from services.llm import LLM


class RAGService:

    @staticmethod
    def create_chain(vector_db):

        # ============================================
        # CHROMA SEMANTIC RETRIEVER
        # ============================================

        retriever = vector_db.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": 5
            }
        )

        # ============================================
        # DOCUMENT CHAIN
        # ============================================

        document_chain = create_stuff_documents_chain(
            llm=LLM.load(),
            prompt=RAG_PROMPT
        )

        # ============================================
        # RETRIEVAL CHAIN
        # ============================================

        retrieval_chain = create_retrieval_chain(
            retriever,
            document_chain
        )

        return retrieval_chain