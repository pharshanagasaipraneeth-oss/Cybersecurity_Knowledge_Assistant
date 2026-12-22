
import streamlit as st

from rag_pipeline import ask_cybersecurity_assistant


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Cybersecurity Knowledge Assistant",
    page_icon="🔐",
    layout="wide"
)


# ==========================================
# 2. APPLICATION HEADER
# ==========================================

st.title("🔐 Cybersecurity Knowledge Assistant")

st.markdown(
    """
    Welcome to the **Cybersecurity Knowledge Assistant**!

    This AI-powered application uses Retrieval-Augmented
    Generation (RAG) to answer questions using cybersecurity
    documents.
    """
)

st.divider()


# ==========================================
# 3. SIDEBAR
# ==========================================

with st.sidebar:

    st.header("About the Project")

    st.write(
        """
        This application uses:

        - Python
        - LangChain
        - Groq LLM
        - HuggingFace Embeddings
        - ChromaDB
        - Streamlit
        """
    )

    st.divider()

    st.subheader("Supported Topics")

    st.write(
        """
        - Cybersecurity Fundamentals
        - Network Security
        - Malware
        - Phishing
        - Ransomware
        - Vulnerabilities
        - Incident Response
        """
    )


# ==========================================
# 4. QUESTION INPUT
# ==========================================

st.subheader("Ask Your Cybersecurity Question")

question = st.text_area(
    "Enter your question:",
    placeholder="Example: How can we prevent phishing attacks?",
    height=120
)


# ==========================================
# 5. GENERATE ANSWER
# ==========================================

if st.button("Get Answer", type="primary"):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        with st.spinner(
            "Searching cybersecurity documents and generating answer..."
        ):

            try:

                answer, sources = ask_cybersecurity_assistant(
                    question
                )

                st.success("Answer generated successfully!")

                st.subheader("🤖 AI Answer")

                st.markdown(answer)

                st.divider()

                st.subheader("📚 Reference Sources")

                if sources:

                    for source in sources:

                        st.write(
                            f"📄 **Document:** {source['document']}"
                        )

                        st.write(
                            f"📃 **Page:** {source['page']}"
                        )

                        st.divider()

                else:

                    st.info("No source references were retrieved.")

            except Exception as error:

                st.error(
                    "Unable to generate an answer. "
                    "Please check the API configuration and logs."
                )

                # Keep sensitive details out of the public interface
                st.exception(error)


# ==========================================
# 6. SAMPLE QUESTIONS
# ==========================================

st.subheader("💡 Sample Questions")

sample_questions = [
    "What is cybersecurity?",
    "How can phishing attacks be prevented?",
    "What is ransomware?",
    "Explain network security.",
    "What is incident response?",
    "Why is multi-factor authentication important?"
]

for sample in sample_questions:

    st.markdown(f"- {sample}")


# ==========================================
# 7. FOOTER
# ==========================================

st.divider()

st.caption(
    "Cybersecurity Knowledge Assistant | "
    "Built with Python, LangChain, Groq, "
    "HuggingFace, ChromaDB and Streamlit."
)
