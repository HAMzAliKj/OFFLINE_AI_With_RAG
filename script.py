
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import streamlit as st
from huggingface_hub import snapshot_download
from tqdm.auto import tqdm


class StreamlitTqdm(tqdm):

    bars = {}
    lock = threading.Lock()

    def __init__(self, *args, **kwargs):
        kwargs.pop("name", None)
        kwargs["file"] = io.StringIO()
        kwargs["disable"] = False

        super().__init__(*args, **kwargs)

        self.bar_id = id(self)

        with StreamlitTqdm.lock:
            StreamlitTqdm.bars[self.bar_id] = str(self)

    def update(self, n=1):
        result = super().update(n)

        with StreamlitTqdm.lock:
            StreamlitTqdm.bars[self.bar_id] = str(self)

        return result

    def close(self):
        super().close()

        with StreamlitTqdm.lock:
            StreamlitTqdm.bars[self.bar_id] = str(self)


# # Streamlit UI
# st.title("Embedding Model Downloader")

# select_model = raw.st.session_state.Select_Embedding_Model

# progress_display = st.empty()

# if st.button("Download Model"):

#     with ThreadPoolExecutor(max_workers=1) as executor:

#         future = executor.submit(
#             snapshot_download,
#             repo_id=st.session_state.key_value_pair[
#             st.session_state.Select_Embedding_Model],
#             local_dir=rf".\models\{select_model}",
#             tqdm_class=StreamlitTqdm
#         )

#         while not future.done():

#             with StreamlitTqdm.lock:
#                 progress_text = "\n".join(
#                     StreamlitTqdm.bars.values()
#                 )

#             progress_display.code(
#                 progress_text or "Starting download..."
#             )

#             time.sleep(0.2)

#         model_path = future.result()

#     progress_display.success(
#         f"Model downloaded successfully!\n{model_path}"
#     )
