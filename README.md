# 🔐 Cybersecurity Knowledge Assistant using RAG (GenAI)

## 📌 Project Overview

The **Cybersecurity Knowledge Assistant** is an AI-powered application built using Retrieval-Augmented Generation (RAG). It helps users understand cybersecurity concepts by answering questions based on uploaded cybersecurity documents.

The application uses LangChain, Groq LLM, HuggingFace embeddings, and ChromaDB to retrieve relevant information and generate context-based answers.

Users can ask questions related to cybersecurity fundamentals, network security, malware, phishing attacks, ransomware, vulnerabilities, incident response, and security best practices.

## 🎯 Project Objectives

- Build an AI-powered cybersecurity knowledge assistant.
- Implement Retrieval-Augmented Generation (RAG).
- Extract and process information from PDF documents.
- Generate embeddings using HuggingFace.
- Store and retrieve document embeddings using ChromaDB.
- Generate natural-language responses using Groq LLM.
- Develop an interactive interface using Streamlit.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| LangChain | RAG application framework |
| Groq LLM | AI response generation |
| HuggingFace | Text embeddings |
| ChromaDB | Vector database |
| PyPDF | PDF document extraction |
| Streamlit | Web application interface |
| Google Colab | Initial development |
| VS Code | Application development |
| GitHub | Version control and project hosting |

## ⚙️ Project Architecture

1. **Document Upload:** Cybersecurity PDF documents are provided as knowledge sources.
2. **Text Extraction:** PyPDF extracts text from PDF documents.
3. **Text Splitting:** Documents are divided into smaller chunks.
4. **Embedding Generation:** HuggingFace converts text chunks into numerical vectors.
5. **Vector Storage:** ChromaDB stores the embeddings.
6. **User Query:** Users enter cybersecurity questions through Streamlit.
7. **Information Retrieval:** Relevant document chunks are retrieved from ChromaDB.
8. **Response Generation:** Groq LLM generates answers using the retrieved context.
9. **Source References:** The application displays the retrieved document names and page numbers.

## 📁 Project Structure

```text
Cybersecurity_Knowledge_Assistant/
│
├── app.py
├── rag_pipeline.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
│
├── cybersecurity_chroma_db/
│   ├── chroma.sqlite3
│   └── other database files
│
└── documents/
    ├── cybersecurity_fundamentals.pdf
    ├── incident_response.pdf
    ├── owasp_top10_2025.pdf
    ├── malware_security.pdf
    └── network_security.pdf
```

## 📦 Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd Cybersecurity_Knowledge_Assistant
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Environment Variables

Create a `.env` file in the project directory.

Add your Groq API key:

```text
GROQ_API_KEY=your_actual_groq_api_key
```

**Important:** Never upload your `.env` file or API key to GitHub.

### 7. Run the Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

## 💡 Sample Questions

Users can ask questions such as:

- What is cybersecurity?
- What is a phishing attack?
- How can we prevent ransomware attacks?
- What is SQL injection?
- What are the different types of malware?
- What is network security?
- What are the steps involved in incident response?
- Why is Multi-Factor Authentication important?

## 🔍 Key Features

- AI-powered cybersecurity question answering.
- Retrieval-Augmented Generation (RAG).
- PDF-based knowledge retrieval.
- Semantic search using HuggingFace embeddings.
- Vector database integration with ChromaDB.
- Context-based responses using Groq LLM.
- Document and page references for retrieved sources.
- Interactive Streamlit interface.

## 🚀 Deployment

The application can be deployed using **Streamlit Community Cloud**.

Deployment steps:

1. Upload the project files to GitHub.
2. Open Streamlit Community Cloud.
3. Connect your GitHub repository.
4. Select `app.py` as the main application file.
5. Add the `GROQ_API_KEY` in Streamlit Secrets.
6. Deploy the application.

Ensure that the ChromaDB database is included in the repository or made available through an appropriate external storage solution.

## 🔐 Security Considerations

- API keys are stored using environment variables.
- Sensitive credentials should never be committed to GitHub.
- The assistant uses retrieved document content as reference information.
- Generated answers should be verified against trusted cybersecurity sources.

## 🔮 Future Enhancements

- Support for additional document formats.
- Chat history and conversational memory.
- Improved document filtering and retrieval.
- More cybersecurity knowledge sources.
- Enhanced user interface.
- Authentication and user management.
- Advanced source citations and document previews.

## 👨‍💻 Author

Developed as a Generative AI project using Python, LangChain, Groq, HuggingFace, ChromaDB, and Streamlit.

## ⭐ Acknowledgement

This project demonstrates the practical application of Generative AI and Retrieval-Augmented Generation in the cybersecurity domain.

If you find this project useful, consider giving the repository a ⭐ on GitHub.
