import streamlit as st

from services.vector_db import VectorDB
from services.rag import RAGService


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📄",
    layout="wide"
)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.title("📄 PDF RAG")

    st.markdown("---")

    st.write("### Settings")

    if st.button("🗑️ Clear Chat", use_container_width=True):

        st.session_state.messages = []

        st.rerun()

    st.markdown("---")

    st.success("✅ Vector Database Loaded")


# =========================================================
# SESSION STATE
# =========================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# =========================================================
# LOAD VECTOR DATABASE + RAG CHAIN
# =========================================================

@st.cache_resource
def load_chain():

    db = VectorDB.load()

    chain = RAGService.create_chain(db)

    return chain


try:

    chain = load_chain()

except Exception as e:

    st.error("❌ Failed to load the RAG system.")
    st.exception(e)
    st.stop()


# =========================================================
# TITLE
# =========================================================

st.title("📄 PDF Question Answering")

st.caption("Ask questions about your uploaded PDF")


# =========================================================
# CHAT HISTORY
# =========================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# =========================================================
# USER INPUT
# =========================================================

question = st.chat_input(
    "Ask a question about your PDF..."
)


if question:

    # -----------------------------------------------------
    # SAVE USER MESSAGE
    # -----------------------------------------------------

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):

        st.markdown(question)


    # -----------------------------------------------------
    # ASSISTANT RESPONSE
    # -----------------------------------------------------

    with st.chat_message("assistant"):

        with st.spinner("🔎 Searching your PDF..."):

            try:

                response = chain.invoke(
                    {
                        "input": question
                    }
                )


                # =================================================
                # GET ANSWER
                # =================================================

                answer = response.get(
                    "answer",
                    "I couldn't find an answer in the uploaded document."
                )


                st.markdown(answer)


                # =================================================
                # SHOW RETRIEVED DOCUMENTS
                # =================================================

                retrieved_docs = response.get(
                    "context",
                    []
                )


                if retrieved_docs:

                    with st.expander(
                        "🔍 View Retrieved Information"
                    ):

                        for i, doc in enumerate(
                            retrieved_docs,
                            start=1
                        ):

                            st.markdown(
                                f"### 📄 Retrieved Chunk {i}"
                            )

                            st.write(
                                doc.page_content
                            )

                            if doc.metadata:

                                st.caption(
                                    f"Source: {doc.metadata}"
                                )

                            st.markdown("---")


                # =================================================
                # SAVE ASSISTANT MESSAGE
                # =================================================

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer
                    }
                )


            except Exception as e:

                st.error(
                    f"❌ Error: {e}"
                )

                st.exception(e)