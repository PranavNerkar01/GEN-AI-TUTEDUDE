# Module 32: Conversational Q&A ChatBot with Message History

A focused single-lecture module that implements the complete conversational RAG chatbot — end-to-end from document indexing to multi-turn Q&A with history.

## Lecture 1 — Q&A RAG Chatbot with Message History

```python
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import create_retrieval_chain, create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory

# 1. Index documents
docs = WebBaseLoader('https://docs.langchain.com').load()
chunks = RecursiveCharacterTextSplitter(chunk_size=1000).split_documents(docs)
db = Chroma.from_documents(chunks, OpenAIEmbeddings())
retriever = db.as_retriever(search_kwargs={'k': 4})

llm = ChatOpenAI(model='gpt-4o', temperature=0)

# 2. Contextualise question with chat history
ctx_prompt = ChatPromptTemplate.from_messages([
    ('system', 'Given chat history, reformulate the user question standalone.'),
    MessagesPlaceholder('chat_history'),
    ('human', '{input}'),
])

hist_retriever = create_history_aware_retriever(llm, retriever, ctx_prompt)

# 3. Answer prompt
ans_prompt = ChatPromptTemplate.from_messages([
    ('system', 'Answer using context only:\n{context}'),
    MessagesPlaceholder('chat_history'),
    ('human', '{input}'),
])

qa_chain = create_stuff_documents_chain(llm, ans_prompt)
rag_chain = create_retrieval_chain(hist_retriever, qa_chain)

# 4. Add memory
store = {}
get_history = lambda sid: store.setdefault(sid, InMemoryChatMessageHistory())
chatbot = RunnableWithMessageHistory(
    rag_chain,
    get_history,
    input_messages_key='input',
    history_messages_key='chat_history',
    output_messages_key='answer',
)

cfg = {'configurable': {'session_id': 's1'}}
r1 = chatbot.invoke({'input': 'What is LangChain?'}, config=cfg)
r2 = chatbot.invoke({'input': 'What did I just ask about?'}, config=cfg)
print(r2['answer'])
```
