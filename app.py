import os
import tempfile
from pathlib import Path
import streamlit as st

from shopping_agent import agent, find_similar

# PAGE CONFIG

st.set_page_config(page_title=" AI Shopping Assistant", page_icon="🛒")

st.title("🛒 AI Shopping Assistant")
st.caption("Tell me what you want to buy, and I'll help you find it!")

# sidebar - Shop by image 

with st.sidebar:
    st.header("shop by image")
    st.caption("upload a photo of a product and I'll find similar items in our store.")


    uploaded_file = st.file_uploader(
        "upload product image ", type=["jpg", "jpeg", "png", "webp"]
    )
    if uploaded_file:
        st.image(uploaded_file, use_container_width=True)

    if uploaded_file and st.button("Find similar products", use_container_width=True):
        suffix = os.path.splitext(uploaded_file.name)[1] or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getvalue())
            image_path = tmp.name

        st.session_state.messages.append(
            {"role": "user", "content": f"I uploaded a product image. Image path: {image_path}"})
        with st.spinner("Checking the image..."):
            answer = find_similar(image_path)
        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()

# CHAT STATE

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):

        if msg["role"] == "user" and msg["content"].startswith("I uploaded a product image"):
            path = msg ["content"].split("Image path:")[-1].strip()
            st.markdown(f"Searching by image : **{os.path.basename(path)}**")

        else:
            st.markdown(msg["content"].replace("$", r"\$"))

# Run agent if there's an unprocessed message (image upload trigger this)

# if(
#     st.session_state.messages
#     and st.session_state.messages[-1]["role"] == "user"
#     and "pending_image" in st.session_state
# ):
#     with st.chat_message("assistant"):
#         with st.spinner("Analyzing image and searching..."):
#             result = agent.invoke({"message": st.session_state.messages})
#             response = result["messages"][-1].content.replace("'", "")
#         st.markdown(response.replace("$", r"\$"))

#     st.session_state.messages.append({"role": "assistant", "content": response})
#     del st.session_state.pending_image
#     st.rerun()

#  TEXT INPUT 


def reply():
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = agent.invoke({"messages": st.session_state.messages})
            response = result["messages"][-1].content
        st.markdown(response.replace("$", r"\$"))
    st.session_state.messages.append({"role": "assistant", "content": response})

if st.session_state.pop("pending_image", False):
    reply()

if prompt := st.chat_input("i want water bottle under 450 with 4+ rating"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    reply()