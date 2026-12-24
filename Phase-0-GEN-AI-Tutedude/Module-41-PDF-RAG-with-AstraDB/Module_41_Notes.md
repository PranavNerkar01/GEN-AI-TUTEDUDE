# Module 41: PDF Query RAG with LangChain and AstraDB

Use DataStax AstraDB — a managed Cassandra-backed vector database — as the vector store for a PDF RAG application.
AstraDB is free-tier available and requires no local infrastructure.

## Lecture 1 — Getting Started with AstraDB

```bash
pip install langchain-astradb astrapy pypdf langchain-openai
```

Get credentials from [astra.datastax.com](https://astra.datastax.com):

```text
ASTRA_DB_APPLICATION_TOKEN=AstraCS:...
ASTRA_DB_API_ENDPOINT=https://UUID-REGION.apps.astra.datastax.com

from langchain_astradb import AstraDBVectorStore
from langchain_openai import OpenAIEmbeddings

vstore = AstraDBVectorStore(
    embedding=OpenAIEmbeddings(),
    collection_name='pdf_rag',
    api_endpoint=os.environ['ASTRA_DB_API_ENDPOINT'],
    token=os.environ['ASTRA_DB_APPLICATION_TOKEN'],
)
print('AstraDB vector store ready')
```

## Lecture 2 — Creating RAG App with AstraDB

```python
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Index PDFs into AstraDB
docs = PyPDFLoader('data/research.pdf').load()
chunks = RecursiveCharacterTextSplitter(chunk_size=1000).split_documents(docs)
vstore.add_documents(chunks)
print(f'Indexed {len(chunks)} chunks to AstraDB')

# RAG chain
retriever = vstore.as_retriever(search_kwargs={'k': 4})
llm = ChatOpenAI(model='gpt-4o', temperature=0)
prompt = ChatPromptTemplate.from_template(
    'Answer using context only:\n{context}\n\nQuestion: {question}'
)
chain = (
    {'context': retriever, 'question': RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
print(chain.invoke('What are the main findings of the research?'))

# AstraDB persists across sessions — no rebuild needed
# vstore.delete_collection() to reset
```
