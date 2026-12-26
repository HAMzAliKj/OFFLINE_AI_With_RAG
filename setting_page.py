
import streamlit as st
import collect_ram_info as ram
import urllib.parse
import os
import threading
from huggingface_hub import get_token, hf_hub_url
import requests
from llama_cpp import Llama


st.set_page_config(layout="wide")

if "selected" not in st.session_state:
    st.session_state.selected = "LLM"
if "download_models" not in st.session_state:
        st.session_state.download_models = []

if "select_llm_models" not in st.session_state:
        st.session_state.select_llm_models = None

if "expanded" not in st.session_state:
    st.session_state.expanded = True

# Select LLM Model For Chat
if "select_llm_models" not in st.session_state:
    st.session_state.select_llm_models = None

import streamlit as st

def local_css(file_name):
    with open(file_name, encoding="utf-8") as f:
        st.html(f"<style>{f.read()}</style>")

local_css("assets/style.css")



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
        "Ornith-1.5-9B" : [
            "ornith-ai/Ornith-1.5-9B-GGUF",
            "Ornith-1.5-9B-Q4_K_M.gguf"
        ]
    }

# Model Cards
model_cards = {
        "Qwen2.5-1.5B-Instruct": """### Introduction

**Qwen2.5** is the latest series of Qwen large language models. For Qwen2.5, we release a number of base language models and instruction-tuned language models ranging from 0.5 to 72 billion parameters. Qwen2.5 brings the following improvements upon Qwen2:

### Key Improvements

  Significantly more knowledge and has greatly improved capabilities in coding and mathematics, thanks to our specialized expert models in these domains.

  Significant improvements in instruction following, generating long texts (over 8K tokens), understanding structured data (e.g, tables), and generating structured outputs especially JSON. 

  More resilient to the diversity of system prompts, enhancing role-play implementation and condition-setting for chatbots.

  Long-context Support up to 128K tokens and can generate up to 8K tokens.

  Multilingual support for over 29 languages, including Chinese, English, French, Spanish, Portuguese, German, Italian, Russian, Japanese, Korean, Vietnamese, Thai, Arabic, and more.""",

        "Qwen2.5-3B-Instruct": """### Introduction

        

**Qwen2.5** is the latest series of Qwen large language models. For Qwen2.5, we release a number of base language models and instruction-tuned language models ranging from 0.5 to 72 billion parameters. Qwen2.5 brings the following improvements upon Qwen2:

### Key Improvements

  Significantly more knowledge and has greatly improved capabilities in coding and mathematics, thanks to our specialized expert models in these domains.

  Significant improvements in instruction following, generating long texts (over 8K tokens), understanding structured data (e.g, tables), and generating structured outputs especially JSON.

  More resilient to the diversity of system prompts, enhancing role-play implementation and condition-setting for chatbots.

  Long-context Support up to 128K tokens and can generate up to 8K tokens.

  Multilingual support for over 29 languages, including Chinese, English, French, Spanish, Portuguese, German, Italian, Russian, Japanese, Korean, Vietnamese, Thai, Arabic, and more.""",

        "smollm2-1.7b-instruct":"""### Introducion

  **SmolLM2** is a family of compact language models available in three size: 135M, 360M, and 1.7B parameters. They are capable of solving a wide range of tasks while being lightweight enough to run on-device. More details in our paper: https://arxiv.org/abs/2502.02737v1

### Key Improvements 
  The 1.7B variant demonstrates significant advances over its predecessor SmolLM1-1.7B, particularly in instruction following, knowledge, reasoning, and mathematics. It was trained on 11 trillion tokens using a diverse dataset combination: FineWeb-Edu, DCLM, The Stack, along with new mathematics and coding datasets that we curated and will release soon. We developed the instruct version through supervised fine-tuning (SFT) using a combination of public datasets and our own curated datasets. We then applied Direct Preference Optimization (DPO) using UltraFeedback.

  The instruct model additionally supports tasks such as text rewriting, summarization and function calling thanks to datasets developed by Argilla such as Synth-APIGen-v0.1. You can find the SFT dataset here: https://huggingface.co/datasets/HuggingFaceTB/smoltalk.

  For more details refer to: https://github.com/huggingface/smollm. You will find pre-training, post-training, evaluation and local inference code.""",



        "Llama-3.2-1B-Instruct": """### Introduction
  The Llama 3.2 collection of multilingual large language models (LLMs) is a collection of pretrained and instruction-tuned generative models in 1B and 3B sizes (text in/text out). The Llama 3.2 instruction-tuned text only models are optimized for multilingual dialogue use cases, including agentic retrieval and summarization tasks. They outperform many of the available open source and closed chat models on common industry benchmarks.

Model Developer: Meta

  Supported Languages: English, German, French, Italian, Portuguese, Hindi, Spanish, and Thai are officially supported. Llama 3.2 has been trained on a broader collection of languages than these 8 supported languages. Developers may fine-tune Llama 3.2 models for languages beyond these supported languages, provided they comply with the Llama 3.2 Community License and the Acceptable Use Policy. Developers are always expected to ensure that their deployments, including those that involve additional languages, are completed safely and responsibly.

  Llama 3.2 Model Family: Token counts refer to pretraining data only. All model versions use Grouped-Query Attention (GQA) for improved inference scalability.

  Model Release Date: Sept 25, 2024

  Status: This is a static model trained on an offline dataset. Future versions may be released that improve model capabilities and safety.
""",


        "Ornith-1.5-9B" : """### Introduction

  Chirp Chirp! 🐦 We are introducing Ornith-1.5, a major step toward building foundation models through end-to-end self-improvement.

  Ornith-1.5 extends Ornith-1.0 (which was developed on top of Qwen3.5 and Gemma4 with additional continued pretraining, mid-training, and post-training) by expanding the self-improvement loop from scaffold and rollout optimization to jointly optimizing task generation, scaffold construction, and solution rollouts. Rather than relying on a fixed set of human-curated tasks and manually designed harnesses, Ornith-1.5 continuously generates new training tasks, discovers effective strategies for solving them, and improves the policy through reinforcement learning. For more details on the task, harness, and rollout reward design, please refer to our.
  
  #### Ornith 1.5 9B
  This model card documents Ornith-1.5-9B, the most lightweight member of the Ornith-1.5 family — a 9B dense model designed for efficient single-GPU deployment, and edge-deployable on mobile devices via its quantized Ornith-1.5-9B-Mobile variant."""
    }



st.markdown("""
<style>
.menu-title {
    font-size: 20px;
    color: #000000;
    margin-bottom: 20px;
    font-weight : 500;
}

div.stButton > button {
    width: 100%;
    text-align: left;
    border: none;
    background: transparent;
    padding: 10px 20px;
    border-radius: 8px;
    color: black;
    font-size: 17px;
    margin-top: 8px
}

div.stButton > button:hover {
    background: #e8dcd7;
    border: none;
    color: black;
}

div.stButton > button[kind="primary"] {
    background: #dfd0ca;
    color: black;
}

/*This is for LLM Prefences */
.bold-text 
{
    font-weight: 600;
    font-size: 30px;
    margin-bottom: 10px;
}

.new-menu
{
    font-size: 21px;
    font-weight: 500;
}

.model-card
{
    font-size: 24px;
    font-weight: 500;
}
</style>
""", unsafe_allow_html=True)

st.sidebar.markdown('<div class="menu-title">APPLICATION SETTINGS</div>',
            unsafe_allow_html=True)

if st.sidebar.button("⚙️   AI Providers       ﹀"):
    st.session_state.expanded = not st.session_state.expanded

if st.session_state.expanded:

    options = [
        "LLM",
        "Vector Database",
        "Embedder",
        "Text Splitter & Chunking",
    ]

    for option in options:
        if st.sidebar.button(
            option,
            key=option,
            type="primary" if st.session_state.selected == option else "secondary"
        ):
            st.session_state.selected = option
            st.rerun()


if st.session_state.selected == "LLM":
    st.markdown(
        '<div class="bold-text">LLM Preference</div>',unsafe_allow_html=True)
      
    st.markdown(
        '<div class="new-menu"">PLEASE SELECT LLM MODEL ACCORDING TO YOU DEVICE NEED OR CLICK ON HERE TO CHECK WHICH YOU WANT TO SELECT</div>',unsafe_allow_html=True)
    st.divider(width="stretch")

    with st.expander("Get System Information", expanded=False):
        st.write(ram.ram_info())

        prompt = f"""
                Analyze this computer's hardware and recommend
                the best LLM from my available models.

                GIVE IN GOOD PROPER FORMAT 
                
                LIKE DIRECT INFORMATION ATLEAST ONE LLM OR MORE IF SYSTEM CAN HANDLE AND WHY 

                SYSTEM INFORMATION:
                {ram.ram_info()}

                AVAILABLE LLM MODELS:
                {models_names.keys()}

                Recommend the best model with reasons.
                """

        url = "https://chatgpt.com/?q=" + urllib.parse.quote(prompt)

        st.link_button("Ask ChatGpt to choose LLM For Your System", url,key="link-button")

st.session_state.select_llm_models = st.selectbox(
        "Download LLM First",
        (
            "Qwen2.5-1.5B-Instruct",
            "Qwen2.5-3B-Instruct",
            "smollm2-1.7b-instruct",
            "Llama-3.2-1B-Instruct",
            "Ornith-1.5-9B"
        ),
        index=None,
    )

if st.session_state.select_llm_models in model_cards:
     st.write(f'<div class="model-card">{st.session_state.select_llm_models}</div>',unsafe_allow_html=True)
     st.write(model_cards[st.session_state.select_llm_models])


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
                timeout=(20, 400)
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

            st.success("Model already downloaded!")

        else:

            job = st.session_state.download_job

            if job and job["status"] == "downloading":

                st.info(
                    f"Downloading: {job['filename']}"
                )

            elif st.button("Download Model",key='download-button'):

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

            st.success("Model downloaded successfully! Reload app to use it")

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


# try:
#         if "select_model_to_chat" not in st.session_state:
#             st.session_state.select_model_to_chat = None

#         if "llm" not in st.session_state:
#             st.session_state.llm = None

#         if "loaded_model" not in st.session_state:
#             st.session_state.loaded_model = None

#         st.session_state.select_model_to_chat = st.selectbox(
#             "Select a model to chat with",
#             st.session_state.download_models[1:],
#             index=None
#         )

#         # Load only if a different model is selected
#         if (
#             st.session_state.select_model_to_chat is not None
#             and st.session_state.select_model_to_chat != st.session_state.loaded_model
#         ):
#             with st.spinner("Loading model..."):

#                 model_path = ".\\model\\" + st.session_state.select_model_to_chat

#                 st.session_state.llm = Llama(
#                     model_path=model_path,
#                     n_ctx=10048,
#                     n_gpu_layers=0,
#                     verbose=False
#                 )

#                 st.session_state.loaded_model = st.session_state.select_model_to_chat
#                 print(f"This llm is use{st.session_state.llm}")
#             st.success("Model loaded successfully!")

# except Exception as e:  # noqa: BLE001
#         st.error(str(e))
