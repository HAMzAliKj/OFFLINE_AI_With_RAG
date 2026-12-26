import os
import tempfile

import streamlit as st
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_community.docstore.document import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from llama_cpp import Llama
from sentence_transformers import CrossEncoder
import time
import os
from dotenv import load_dotenv
from groq import Groq
import rag_embedding_model_select


load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq()
st.session_state.client = client 


def app():
    if "splitter" not in st.session_state:
        st.session_state.splitter = ""
    if "embedding_model" not in st.session_state:
        st.session_state.embedding_model = None
    if "download_models" not in st.session_state:
        st.session_state.download_models = []

    # Load Reranker Model At Start
    if 'reranker' not in st.session_state:
        st.session_state.reranker = None
    st.session_state.reranker = CrossEncoder(
            r".\reranker",
            device="cpu",
            local_files_only = True )

    # Load Embedding Model At Once
    if "Select_Embedding_Model" not in st.session_state:
        st.session_state.Select_Embedding_Model = None
    st.session_state.embedding_model = HuggingFaceEmbeddings(
            model_name=r"models\Bge-Small-Embedding",
            model_kwargs={"local_files_only": True},
            encode_kwargs={"normalize_embeddings": True})
    
    if "small_splitter" not in st.session_state : 
        st.session_state.small_splitter = ""

    st.session_state.splitter = RecursiveCharacterTextSplitter(chunk_size=2500, chunk_overlap=0,separators=["\n\n"])
    st.session_state.small_splitter = RecursiveCharacterTextSplitter(chunk_size=600,chunk_overlap=150)

    st.session_state.Select_Embedding_Model = st.sidebar.selectbox(
    "DOWNLOAD LARGE EMBEDDING MODELS",
    (
        "Bge-Base-Large",
        "Bge-Small-Embedding"
    ),
    key="embedding_model_selector",
    index=None
)
    if st.session_state.Select_Embedding_Model is not None:
        rag_embedding_model_select.download_bar()


#     Load_Embedding_Model = st.button(
#         "Load Your Embedding Model"
#     )
#     Reranker = st.sidebar.button(
#         "Load Reranker"
#     )

#     if Load_Embedding_Model:
#         st.session_state.embedding_model = HuggingFaceEmbeddings(
#         model_name=r"models\Bge-Small-Embedding",
#         model_kwargs={"local_files_only": True},
#         encode_kwargs={"normalize_embeddings": True}
#     )
#         st.sidebar.success("Model loaded successfully!")

#     if Reranker:
#         st.session_state.reranker = CrossEncoder(
#         r".\reranker",
#         device="cpu",
#         local_files_only = True   
# )
#         st.sidebar.success("Model Loaded Successfully")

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
                        n_ctx=10008,
                        n_threads=5,
                        n_threads_batch=5,
                        n_batch=222,
                        
                        n_gpu_layers=0,
                        use_mmap=True,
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
                                doc_store = Document(page_content=doc_pg +  " ** page_number_of_document **  " + str(doc.metadata['page']))
                                doc_list.append(doc_store)
                        st.write("Embedding Start")
                        vector_db = FAISS.from_documents(doc_list,embedding=st.session_state.embedding_model)
                        st.write("EmbeddingCreated")
                        retriever = vector_db.as_retriever(search_type="similarity",
                            search_kwargs={"k": 3})
                        bm25_retriever = BM25Retriever.from_documents(doc_list)
                        bm25_retriever.k = 3
                        retrieverz = EnsembleRetriever(
                        retrievers=[retriever, bm25_retriever],
                        weights=[0.7, 0.3]
)
                        
                        user_input = st.text_input("",placeholder="Write Question")
                        start = time.perf_counter()
                        if user_input:
                            chain = retrieverz.invoke(user_input)

                            def reranker_get_top(question , iteration):
                                pairs = [
                                    (question,i.page_content)
                                    for i in iteration
                                ]
                                scores = st.session_state.reranker.predict(pairs)
                                high_rank = [
                                    (scores[i],iteration[i])
                                    for i in range(len(iteration))
                                ]
                                sorts = sorted(high_rank,reverse=True)
                                only_two = []
                                for i in sorts[:2]:
                                    only_two.append(i[1])

                                return only_two

                            if "first_two" not in st.session_state:
                                st.session_state.first_two = reranker_get_top(user_input,chain)
                            st.write(st.session_state.first_two)
                            # only_two = reranker_get_top(user_input,chain)

                            st.write(st.session_state.first_two)
                            if "second_top" not in st.session_state:
                                st.session_state.second_top = reranker_get_top(user_input,st.session_state.first_two)
                            st.write(st.session_state.second_top)

                            
                            
                            response = st.session_state.llm.create_chat_completion(
                                    messages=[
                                        {
                                            "role": "system",
                                            "content": """You are a helpful RAG assistant. Answer the user's question using only the provided document context. Do not use outside knowledge or make up information."
                                            Keep answers clear, accurate, and concise.
                                            
                                            AT LAST GIVE DOCUMENT PAGE NUMBER FROM WHERE YOU GIVE ANSWER"""
                                        },
                                        {
                                            "role": "user",
                                            "content": f"""
                                            Question: {user_input}

                                            Document Context:
                                            {st.session_state.second_top}
                                            """
                                        }
                                    ],
                                    temperature=0.3
                                )
                            close = time.perf_counter() - start
                            st.write("Worked:", round(close, 2), "seconds")
                            st.write(response['choices'][0]['message']['content'])



                    finally:
                        os.remove(temp_path)

    except Exception as e:  # noqa: BLE001
            st.sidebar.error(str(e))


if __name__ == "__main__":
     app()