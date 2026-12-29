import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="DocuMind", page_icon="📄")
st.title("📄 DocuMind")
st.caption("Upload a PDF and ask questions about it.")

# Streamlit reruns this file on every click, so we keep data in session_state
if "doc_id" not in st.session_state:
    st.session_state.doc_id = None
    st.session_state.messages = []


# ---------- Sidebar: upload ----------
with st.sidebar:
    st.header("Upload PDF")
    pdf = st.file_uploader("Choose a PDF", type="pdf")

    if pdf is not None and st.button("Process document"):
        with st.spinner("Reading and embedding the PDF... this can take a minute"):
            response = requests.post(
                API_URL + "/documents/upload",
                files={"file": (pdf.name, pdf.getvalue(), "application/pdf")},
            )

        if response.status_code == 200:
            info = response.json()
            st.session_state.doc_id = info["document_id"]
            st.session_state.messages = []
            st.success(
                f"{info['filename']}: {info['total_pages']} pages, "
                f"{info['total_chunks']} chunks"
            )
        else:
            st.error(response.json().get("detail", "Upload failed."))


# ---------- Show earlier messages ----------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        for source in message.get("sources", []):
            st.caption(f"📌 {source['filename']} | page {source['page']}: {source['snippet']}...")


# ---------- Ask a new question ----------
question = st.chat_input("Ask a question about your document")

if question:
    if st.session_state.doc_id is None:
        st.warning("Upload and process a PDF first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = requests.post(
                    API_URL + "/chat/ask",
                    json={"document_id": st.session_state.doc_id, "question": question},
                )

            if response.status_code == 200:
                data = response.json()
                st.write(data["answer"])
                for source in data["sources"]:
                    st.caption(f"📌 {source['filename']} | page {source['page']}: {source['snippet']}...")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": data["answer"],
                    "sources": data["sources"],
                })
            else:
                st.error(response.json().get("detail", "Something went wrong."))
