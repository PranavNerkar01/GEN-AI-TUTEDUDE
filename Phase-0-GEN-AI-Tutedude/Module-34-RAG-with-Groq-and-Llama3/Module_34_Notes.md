# Module 34: RAG Document Q&A with Groq API and LLaMA 3

Full RAG pipeline using Groq's ultra-fast LLaMA 3 inference. Upload PDFs, embed with HuggingFace (free), retrieve with FAISS, answer with Groq.

## Lecture 1 — Getting Started with ChatGroq RAG

```bash
pip install langchain langchain-groq langchain-community
pip install faiss-cpu pypdf sentence-transformers streamlit
```

`.env`:

```text
GROQ_API_KEY=gsk_...
```

## Lecture 2 — End-to-End Groq RAG Application

```python
import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from dotenv import load_dotenv

load_dotenv()

st.title('RAG Q&A — Groq + LLaMA 3')

llm = ChatGroq(model='llama3-8b-8192', temperature=0)

@st.cache_resource
def build_vectorstore():
    docs = PyPDFDirectoryLoader('pdfs/').load()
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000).split_documents(docs)
    embed = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
    return FAISS.from_documents(chunks, embed)

db = build_vectorstore()
retriever = db.as_retriever(search_kwargs={'k': 4})

prompt = ChatPromptTemplate.from_template(
    'Answer using only context:\n{context}\nQuestion: {input}'
)

chain = create_retrieval_chain(retriever, create_stuff_documents_chain(llm, prompt))

q = st.text_input('Ask about your PDFs:')
if q:
    result = chain.invoke({'input': q})
    st.write(result['answer'])
    with st.expander('Sources'):
        for doc in result['context']:
            st.write(doc.metadata['source'], '-', doc.page_content[:200])
```
