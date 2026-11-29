import os

import streamlit as st
from huggingface_hub import hf_hub_download
from langchain_text_splitters import RecursiveCharacterTextSplitter
from llama_cpp import Llama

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


model_folder_path = r".\model"
st.session_state.download_models = os.listdir(model_folder_path)

if st.session_state.select_llm_models == None:
    st.sidebar.warning("Please select a model to download.")
else:
    print(st.session_state.select_llm_models)

if st.session_state.select_llm_models in models_names:
    if (
        models_names[st.session_state.select_llm_models][1]
        in st.session_state.download_models
    ):
        st.sidebar.write("Model already downloaded:", st.session_state.select_llm_models)
    else:
        model_path = hf_hub_download(
            repo_id=models_names[st.session_state.select_llm_models][0],
            filename=models_names[st.session_state.select_llm_models][1],
            local_dir=r".\model",
        )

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

# if "messages" not in st.session_state:
#     st.session_state.messages = []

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

except Exception as e:
    st.error(str(e).split("\n")[0])