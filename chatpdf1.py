import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate

# ------------------------------
# Load environment variables
# ------------------------------
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    st.error("❌ GROQ_API_KEY not found in .env file.")
    st.stop()

# ------------------------------
# Extract text from PDFs
# ------------------------------
def get_pdf_text(pdf_docs):
    """Extracts all text from uploaded PDFs."""
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text
    return text

# ------------------------------
# Split text into chunks
# ------------------------------
def get_text_chunks(text):
    """Splits text into manageable chunks for embeddings."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    return text_splitter.split_text(text)

# ------------------------------
# Create FAISS vector store
# ------------------------------
def get_vector_store(text_chunks):
    """Creates and saves FAISS vector store."""
    if not text_chunks:
        st.warning("⚠️ No valid text found in the uploaded PDF(s).")
        return None
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")
    return vector_store

# ------------------------------
# Create Groq QA chain
# ------------------------------
def get_conversational_chain():
    """Creates QA chain using Groq LLM."""
    prompt_template = """Answer the question as detailed as possible from the provided context.
If the answer is not available in the context, say "Answer is not available in the context."
Do not fabricate information.

Context:
{context}

Question:
{question}

Answer:"""

    model = ChatGroq(
        temperature=0.3,
        model_name="mixtral-8x7b-32768",  # You can also try llama3-70b-8192
        groq_api_key=groq_api_key
    )
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    return load_qa_chain(model, chain_type="stuff", prompt=prompt)

# ------------------------------
# Answer user's question
# ------------------------------
def answer_user_question(user_question):
    """Loads FAISS index and answers the question."""
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    if not os.path.exists("faiss_index"):
        st.error("❌ Vector store not found. Please upload and process PDFs first.")
        return

    try:
        db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
        docs = db.similarity_search(user_question)
    except Exception as e:
        st.error(f"Error loading vector store: {e}")
        return

    chain = get_conversational_chain()
    response = chain({"input_documents": docs, "question": user_question}, return_only_outputs=True)
    st.write("**💬 Reply:**", response["output_text"])

# ------------------------------
# Streamlit App UI
# ------------------------------
def main():
    st.set_page_config(page_title="Chat with Your PDFs (Groq)", page_icon="📚")
    st.header("📚 Chat with Your PDFs using Groq LLM", divider='rainbow')

    if "processed" not in st.session_state:
        st.session_state.processed = False

    # User question input
    user_question = st.text_input("🔎 Ask a question from the uploaded PDF(s):")
    if user_question:
        answer_user_question(user_question)

    # Sidebar for file upload
    with st.sidebar:
        st.title("📂 Upload Section")
        pdf_docs = st.file_uploader("Upload your PDF files here", accept_multiple_files=True)
        if st.button("📤 Submit & Process"):
            if not pdf_docs:
                st.warning("Please upload at least one PDF file.")
            else:
                with st.spinner("⏳ Processing..."):
                    raw_text = get_pdf_text(pdf_docs)
                    text_chunks = get_text_chunks(raw_text)
                    vector_store = get_vector_store(text_chunks)
                    if vector_store:
                        st.session_state.processed = True
                        st.success("✅ PDFs processed and indexed!")

if __name__ == "__main__":
    main()
