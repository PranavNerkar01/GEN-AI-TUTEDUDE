# Module 35: Conversational Q&A Chat with PDF ChatBot

Upload one or more PDFs via Streamlit, index them, and chat with multi-turn memory — answers reference specific pages and remember previous questions.

## Lecture 1 — Setup and Loading PDFs

```bash
pip install langchain langchain-openai pypdf chromadb streamlit
```

Upload PDFs in Streamlit:

```python
uploaded = st.file_uploader('Upload PDFs', type='pdf', accept_multiple_files=True)

import tempfile, os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

if uploaded:
    all_docs = []
    for f in uploaded:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
            tmp.write(f.read())
            tmp_path = tmp.name
        all_docs.extend(PyPDFLoader(tmp_path).load())
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000).split_documents(all_docs)
    db = Chroma.from_documents(chunks, OpenAIEmbeddings())
    st.success(f'Indexed {len(chunks)} chunks from {len(uploaded)} PDFs')
```

## Lecture 2 — Conversational RAG with History

```python
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model='gpt-4o', temperature=0)
retriever = db.as_retriever(search_kwargs={'k': 4})

ctx_q = ChatPromptTemplate.from_messages([
    ('system', 'Reformulate user question as standalone given history.'),
    MessagesPlaceholder('chat_history'),
    ('human', '{input}'),
])

ans_q = ChatPromptTemplate.from_messages([
    ('system', 'Answer from context:\n{context}'),
    MessagesPlaceholder('chat_history'),
    ('human', '{input}'),
])

rag = create_retrieval_chain(
    create_history_aware_retriever(llm, retriever, ctx_q),
    create_stuff_documents_chain(llm, ans_q),
)

store = {}
bot = RunnableWithMessageHistory(
    rag,
    lambda sid: store.setdefault(sid, InMemoryChatMessageHistory()),
    input_messages_key='input',
    history_messages_key='chat_history',
    output_messages_key='answer',
)

# Streamlit chat interface
if 'msgs' not in st.session_state:
    st.session_state.msgs = []
for m in st.session_state.msgs:
    st.chat_message(m['role']).write(m['content'])
if q := st.chat_input('Ask about your PDFs...'):
    st.session_state.msgs.append({'role': 'user', 'content': q})
    r = bot.invoke({'input': q}, config={'configurable': {'session_id': 'pdf_chat'}})
    st.session_state.msgs.append({'role': 'assistant', 'content': r['answer']})
    st.rerun()
```
