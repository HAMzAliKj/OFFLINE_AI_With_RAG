import os
import tempfile

import streamlit as st
from langchain_community.docstore.document import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from llama_cpp import Llama


def app():
    if "splitter" not in st.session_state:
        st.session_state.splitter = ""
    if "embedding_model" not in st.session_state:
        st.session_state.embedding_model = None
    if "download_models" not in st.session_state:
        st.session_state.download_models = []

    st.session_state.splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)

    Load_Embedding_Model = st.sidebar.button(
        "Load Embedding Model"
    )

    if Load_Embedding_Model:
        st.session_state.embedding_model = HuggingFaceEmbeddings(
        model_name="models/embedding-model",
        model_kwargs={"local_files_only": True},
        encode_kwargs={"normalize_embeddings": True}
    )
        st.sidebar.success("Model loaded successfully!")

    model_folder_path = r".\model"
    st.session_state.download_models = os.listdir(model_folder_path)

    try:
            if "select_model_to_chat" not in st.session_state:
                st.session_state.select_model_to_chat = None

            if "llm" not in st.session_state:
                st.session_state.llm = None

            if "loaded_model" not in st.session_state:
                st.session_state.loaded_model = None

            st.session_state.select_model_to_chat = st.sidebar.selectbox(
                "Select a model to chat with",
                st.session_state.download_models[1:],
                index=None
            )

            # Load only if a different model is selected
            if (
                st.session_state.select_model_to_chat is not None
                and st.session_state.select_model_to_chat != st.session_state.loaded_model
            ):
                with st.spinner("Loading model..."):

                    model_path = ".\\model\\" + st.session_state.select_model_to_chat

                    st.session_state.llm = Llama(
                        model_path=model_path,
                        n_ctx=2048,
                        n_gpu_layers=0,
                        verbose=False
                    )

                    st.session_state.loaded_model = st.session_state.select_model_to_chat
                    print(f"This llm is use{st.session_state.llm}")
                st.sidebar.success("Model loaded successfully!")

            if st.session_state.select_model_to_chat is not None:
                st.write("Hello")

                upload_file = st.file_uploader("Choose a PDF",type=['pdf'],accept_multiple_files=False)
                if upload_file is not None:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp:
                        temp.write(upload_file.getvalue())
                        temp_path = temp.name

                    try:
                        loader = PyPDFLoader(temp_path)
                        documents = loader.load()

                        doc_list = []
                        for doc in documents:
                            pg = st.session_state.splitter.split_text(doc.page_content)

                            for doc_pg in pg:
                                doc_store = Document(page_content=doc_pg + "page_number" + str(doc.metadata['page']))
                                doc_list.append(doc_store)
                        st.write("Embedding Start")
                        vector_db = FAISS.from_documents(doc_list,embedding=st.session_state.embedding_model)
                        st.write("EmbeddingCreated")
                        retriever = vector_db.as_retriever(search_type="similarity",
                            search_kwargs={"k": 5})
                        user_input = st.text_input("",placeholder="Write Question")
                        if user_input:
                            chain = retriever.invoke(user_input)
                            strs = "\n\n".join(d.page_content for d in chain)
                            st.write(strs)
                            
                            response = st.session_state.llm.create_chat_completion(
                                    messages=[
                                        {
                                            "role": "system",
                                            "content": """You are a helpful RAG assistant. Answer the user's question using only the provided document context. Do not use outside knowledge or make up information."
                                            Keep answers clear, accurate, and concise."""
                                        },
                                        {
                                            "role": "user",
                                            "content": f"""
                                            Question: {user_input}

                                            Document Context:
                                            {strs}
                                            """
                                        }
                                    ],
                                    temperature=0.3
                                )
                            st.write(response['choices'][0]['message']['content'])


                    finally:
                        os.remove(temp_path)

    except Exception as e:  # noqa: BLE001
            st.sidebar.error(str(e))


if __name__ == "__main__":
     app()