
import streamlit as st
import hashlib

from rag_pipeline import (
    process_document,
    retrieve_sources,
    generate_answer
)

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="DocuMind | AI Document Assistant",
    page_icon="📄",
    layout="wide"
)

# -----------------------------------
# CUSTOM DESIGN
# -----------------------------------

st.markdown("""
<style>
    .stApp {
        background-color: #f5f7fb;
    }

    .main-title {
        font-size: 34px;
        font-weight: 750;
        color: #172554;
        margin-bottom: 5px;
    }

    .subtitle {
        color: #64748b;
        font-size: 16px;
        margin-bottom: 25px;
    }

    .info-card {
        background: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        margin-bottom: 15px;
    }

    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }

    [data-testid="stChatMessage"] {
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------
# SESSION STATE INITIALIZATION
# -----------------------------------

defaults = {
    "collection_name": None,
    "document_name": None,
    "active_file_hash": None,
    "total_chunks": 0,
    "chat_history": [],
    "uploader_version": 0
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# -----------------------------------
# SIDEBAR
# -----------------------------------

with st.sidebar:

    st.title("📄 DocuMind")

    st.caption("AI-powered document intelligence")

    st.divider()

    st.subheader("Your document")

    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        key=f"pdf_uploader_{st.session_state.uploader_version}"
    )

    current_file_hash = None

    if uploaded_file is not None:

        pdf_bytes = uploaded_file.getvalue()

        current_file_hash = hashlib.sha256(
            pdf_bytes
        ).hexdigest()

        st.caption(f"Selected: {uploaded_file.name}")

        if st.button(
            "Process Document",
            use_container_width=True
        ):

            try:

                with st.spinner("Reading and processing PDF..."):

                    collection_name, total_chunks = process_document(
                        pdf_bytes
                    )

                    st.session_state.collection_name = collection_name
                    st.session_state.document_name = uploaded_file.name
                    st.session_state.active_file_hash = current_file_hash
                    st.session_state.total_chunks = total_chunks
                    st.session_state.chat_history = []

                st.success("Document processed successfully!")

            except Exception as e:

                st.error(f"Processing failed: {e}")

    # Check selected PDF against processed PDF

    document_is_ready = (
        uploaded_file is not None
        and st.session_state.active_file_hash is not None
        and current_file_hash == st.session_state.active_file_hash
    )

    if document_is_ready:

        st.divider()

        st.subheader("Document status")

        st.success("Ready for questions")

        st.write(
            f"**File:** {st.session_state.document_name}"
        )

        st.write(
            f"**Chunks:** {st.session_state.total_chunks}"
        )

    elif st.session_state.collection_name is not None:

        st.info(
            "Process the selected PDF to start a new document session."
        )

    st.divider()


# -----------------------------------
# NEW CHAT BUTTON
# -----------------------------------

with st.sidebar:

    if st.button(
        "➕ New Chat",
        key="new_chat_button",
        use_container_width=True
    ):
        st.session_state["chat_history"] = []
        st.rerun()

    # -----------------------------------
    # CLEAR DOCUMENT AND CHAT
    # -----------------------------------

    if st.button(
        "🗑️ Clear document and chat",
        use_container_width=True
    ):

        st.session_state.collection_name = None
        st.session_state.document_name = None
        st.session_state.active_file_hash = None
        st.session_state.total_chunks = 0
        st.session_state.chat_history = []

        # Change uploader key to reset the selected PDF
        st.session_state.uploader_version += 1

        st.rerun()

    st.divider()

    st.caption(
        "Built with Python · Streamlit · ChromaDB · Gemini"
    )


# -----------------------------------
# MAIN PAGE
# -----------------------------------

st.markdown(
    '<div class="main-title">AI Document Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Upload a document, explore its content, and get answers using AI.</div>',
    unsafe_allow_html=True
)


if not document_is_ready:

    st.info(
        "👈 Upload a PDF in the sidebar and click "
        "**Process Document** to begin."
    )

else:

    st.markdown(
        f"""
        <div class="info-card">
            <strong>📄 {st.session_state.document_name}</strong><br>
            <span style="color:#64748b;">
                Your document is ready. Ask questions about its content.
            </span>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("Conversation")

    # -----------------------------------
    # CHAT INPUT
    # -----------------------------------

    question = st.chat_input(
        "Ask a question about your document..."
    )

    if question:

        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        try:

            with st.spinner(
                "Searching your document and generating an answer..."
            ):

                sources = retrieve_sources(
                    question,
                    st.session_state.collection_name
                )

                context = "\n\n".join(
                    source["text"] for source in sources
                )

                answer = generate_answer(
                    question,
                    context
                )

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })

        except Exception as e:

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": f"Sorry, something went wrong: {e}",
                "sources": []
            })

    # -----------------------------------
    # DISPLAY CHAT HISTORY
    # -----------------------------------

    if not st.session_state.chat_history:

        st.caption(
            "💬 Your conversation will appear here."
        )

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                sources = message.get("sources", [])

                if sources:

                    with st.expander(
                        "📚 View retrieved sources"
                    ):

                        for index, source in enumerate(
                            sources,
                            start=1
                        ):

                            st.markdown(
                                f"**Source {index} · Page {source['page']}**"
                            )

                            st.write(source["text"])

                            if index < len(sources):
                                st.divider()
