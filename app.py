
import streamlit as st
from rag_pipeline import ask_cybersecurity_assistant

st.set_page_config(
    page_title="Cybersecurity Knowledge Assistant",
    page_icon="🔐",
    layout="wide"
)

st.title("🔐 Cybersecurity Knowledge Assistant")

st.write(
    "An AI-powered assistant that answers cybersecurity "
    "questions using Retrieval-Augmented Generation (RAG)."
)

st.markdown("---")

st.subheader("Ask your cybersecurity question")

question = st.text_area(
    "Enter your question:",
    placeholder="Example: How can I prevent phishing attacks?",
    height=120
)

if st.button("Get Answer", type="primary"):

    if not question.strip():
        st.warning("Please enter a question.")

    else:
        with st.spinner("Analyzing cybersecurity documents..."):

            try:
                answer, sources = ask_cybersecurity_assistant(
                    question
                )

                st.subheader("Answer")
                st.write(answer)

                st.subheader("Reference Sources")

                if sources:
                    for source in sources:
                        st.write(
                            f"📄 {source['document']} "
                            f"- Page {source['page']}"
                        )
                else:
                    st.info("No source documents were retrieved.")

            except Exception as e:
                st.error(f"An error occurred: {e}")

st.markdown("---")

st.caption(
    "Cybersecurity Knowledge Assistant | "
    "Built using LangChain, Groq, HuggingFace, "
    "ChromaDB and Streamlit."
)
