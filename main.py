import os
import threading

import requests
import streamlit as st
from huggingface_hub import get_token, hf_hub_url
from langchain_text_splitters import RecursiveCharacterTextSplitter
from llama_cpp import Llama


def app():

    st.markdown("""
    <style>
    .private-title {
        text-align: center;
        font-size: 42px;
        font-weight: 800;
        letter-spacing: -1px;
        padding: 15px 0;
        background: linear-gradient(90deg, #60A5FA, #A78BFA);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    </style>

    <div class="private-title">OFFLINE GPT</div>
    """, unsafe_allow_html=True)

    if "splitter" not in st.session_state:
        st.session_state.splitter = RecursiveCharacterTextSplitter(
            chunk_size=600, chunk_overlap=180
        )
    if "doc_list" not in st.session_state:
        st.session_state.doc_list = []
    if "download_models" not in st.session_state:
        st.session_state.download_models = []
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "select_llm_models" not in st.session_state:
        st.session_state.select_llm_models = None

    st.session_state.select_llm_models = st.sidebar.selectbox(
        "Download LLM First",
        (
            "Qwen2.5-1.5B-Instruct",
            "Qwen2.5-3B-Instruct",
            "smollm2-1.7b-instruct",
            "Llama-3.2-1B-Instruct",
        ),
        index=None,
    )

    models_names = {
        "Qwen2.5-1.5B-Instruct": [
            "bartowski/Qwen2.5-1.5B-Instruct-GGUF",
            "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
        ],
        "Qwen2.5-3B-Instruct": [
            "bartowski/Qwen2.5-3B-Instruct-GGUF",
            "Qwen2.5-3B-Instruct-Q4_K_M.gguf",
        ],
        "smollm2-1.7b-instruct": [
            "HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF",
            "smollm2-1.7b-instruct-q4_k_m.gguf",
        ],
        "Llama-3.2-1B-Instruct": [
            "bartowski/Llama-3.2-1B-Instruct-GGUF",
            "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        ],
    }


    # model_folder_path = r".\model"
    # st.session_state.download_models = os.listdir(model_folder_path)

    # if st.session_state.select_llm_models == None:
    #     st.sidebar.warning("Please select a model to download.")
    # else:
    #     print(st.session_state.select_llm_models)

    # if st.session_state.select_llm_models in models_names:
    #     if (
    #         models_names[st.session_state.select_llm_models][1]
    #         in st.session_state.download_models
    #     ):
    #         st.sidebar.write("Model already downloaded:", st.session_state.select_llm_models)
    #     else:
    #         model_path = hf_hub_download(
    #             repo_id=models_names[st.session_state.select_llm_models][0],
    #             filename=models_names[st.session_state.select_llm_models][1],
    #             local_dir=r".\model",
    #         )


    # -------------------------------------------------------------------

    def download_model_worker(repo_id, filename, model_path, state):

        temp_path = model_path + ".part"

        try:
            url = hf_hub_url(repo_id=repo_id, filename=filename)

            # Use your saved Hugging Face authentication token
            token = get_token()

            headers = {}
            if token:
                headers["Authorization"] = f"Bearer {token}"

            with requests.get(
                url,
                headers=headers,
                stream=True,
                timeout=(20, 60)
            ) as response:

                response.raise_for_status()

                state["total"] = int(
                    response.headers.get("content-length", 0)
                )

                with open(temp_path, "wb") as file:

                    for chunk in response.iter_content(
                        chunk_size=1024 * 1024
                    ):

                        if state["cancel"].is_set():
                            state["status"] = "cancelled"
                            break

                        if chunk:
                            file.write(chunk)
                            state["downloaded"] += len(chunk)

            # File is now closed, so Windows can safely delete it
            if state["cancel"].is_set():

                if os.path.exists(temp_path):
                    os.remove(temp_path)

                state["status"] = "cancelled"

            else:
                os.replace(temp_path, model_path)
                state["status"] = "completed"

        except Exception as e:  # noqa: BLE001

            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except PermissionError:
                    pass

            state["error"] = str(e).split("\n")[0]
            state["status"] = "error"



    model_folder_path = r".\model"
    os.makedirs(model_folder_path, exist_ok=True)

    st.session_state.download_models = os.listdir(model_folder_path)

    if "download_job" not in st.session_state:
        st.session_state.download_job = None

    if st.session_state.select_llm_models is not None:

        repo_id, filename = models_names[
            st.session_state.select_llm_models
        ]

        model_path = os.path.join(model_folder_path, filename)

        # Check if model already exists
        if os.path.isfile(model_path):

            st.sidebar.success("Model already downloaded!")

        else:

            job = st.session_state.download_job

            if job and job["status"] == "downloading":

                st.sidebar.info(
                    f"Downloading: {job['filename']}"
                )

            elif st.sidebar.button("Download Model"):

                state = {
                    "filename": filename,
                    "downloaded": 0,
                    "total": 0,
                    "status": "downloading",
                    "cancel": threading.Event(),
                    "error": None
                }

                st.session_state.download_job = state

                thread = threading.Thread(
                    target=download_model_worker,
                    args=(repo_id, filename, model_path, state),
                    daemon=True
                )

                thread.start()

    # Live progress UI
    @st.fragment(run_every="500ms")
    def download_progress():

        job = st.session_state.download_job

        if not job:
            return

        if job["status"] == "downloading":

            downloaded = job["downloaded"]
            total = job["total"]

            if total > 0:

                percent = downloaded / total

                st.progress(
                    min(percent, 1.0),
                    text=f"Downloading: {percent * 100:.1f}%"
                )

                st.caption(
                    f"{downloaded / 1024**2:.2f} MB / "
                    f"{total / 1024**2:.2f} MB"
                )

            else:
                st.write(
                    f"Downloaded: {downloaded / 1024**2:.2f} MB"
                )

            if st.button("Cancel Download", key="cancel_download"):

                job["cancel"].set()
                st.info("Cancelling download...")

        elif job["status"] == "completed":

            st.success("Model downloaded successfully!")

            st.session_state.download_models = os.listdir(
                r".\model"
            )

        elif job["status"] == "cancelled":

            if not job.get("toast_shown", False):
                st.toast("Download cancelled!", icon="⚠️")
                job["toast_shown"] = True

        elif job["status"] == "error":

            st.error(job["error"])


    download_progress()


    # --------------------------------------------------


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

    except Exception as e:  # noqa: BLE001
        st.sidebar.error(str(e))


    # Display previous conversation
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    try:
        inp = st.chat_input(placeholder="Enter your prompt here")

        if inp:
            with st.chat_message("user"):
                st.markdown(inp)

            # Store user message
            st.session_state.messages.append({
                "role": "user",
                "content": inp
            })

            # Get only the last 5 conversation turns' messages
            recent_messages = st.session_state.messages[-9:]

            result = st.session_state.llm.create_chat_completion(
                messages=recent_messages,
                temperature=0.3,
                max_tokens=500
            )

            response = result["choices"][0]["message"]["content"]

            with st.chat_message("assistant"):
                st.markdown(response)

            # Store AI response
            st.session_state.messages.append({
                "role": "assistant",
                "content": response
            })

    except Exception as e:  # noqa: BLE001
        st.error(str(e).split("\n")[0])



if __name__ == "__main__":
    app()