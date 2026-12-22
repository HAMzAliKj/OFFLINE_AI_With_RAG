

import os
import time
from concurrent.futures import ThreadPoolExecutor

import streamlit as st
from huggingface_hub import snapshot_download

import script



def download_bar():
    if "Download_Embedding_Model" not in st.session_state:
        st.session_state.Download_Embedding_Model = []
    # if "Select_Embedding_Model" not in st.session_state:
    #     st.session_state.Select_Embedding_Model = None
    if "key_value_pair" not in st.session_state:
        st.session_state.key_value_pair = {}

    st.session_state.key_value_pair = {
        "Bge-Base-Large" : "BAAI/bge-base-en-v1.5"
    }



    # st.session_state.Select_Embedding_Model = st.sidebar.selectbox(
    #     "DOWNLOAD LARGE EMBEDDING MODELS",
    #     (
    #         "Bge-Base-Large",
    #         "Bge-Small-Embedding"
    #     ),
    #     key="embedding_model_selectors",
    #     index=None
    # )

    st.session_state.Download_Embedding_Model = os.listdir(r".\models")
    progress_display = st.empty()
    if st.session_state.Select_Embedding_Model is not None:

        if st.session_state.Select_Embedding_Model in st.session_state.Download_Embedding_Model:
            st.sidebar.success("Model already downloaded!")
        else:
            with ThreadPoolExecutor(max_workers=1) as executor:
            
                    future = executor.submit(
                        snapshot_download,
                        repo_id=st.session_state.key_value_pair[
                        st.session_state.Select_Embedding_Model],
                        
                        local_dir=rf".\models\{st.session_state.Select_Embedding_Model}",
                        tqdm_class=script.StreamlitTqdm
                    )
            
                    while not future.done():
            
                        with script.StreamlitTqdm.lock:
                            progress_text = "\n".join(
                                script.StreamlitTqdm.bars.values()
                            )
            
                        progress_display.code(
                            progress_text or "Starting download..."
                        )
            
                        time.sleep(0.2)
            
                    model_path = future.result()
            
            progress_display.success(
                    f"Model downloaded successfully!\n{model_path}"
                )