# Module 31: Building Chatbots with Conversation History

Build multi-turn chatbots in LangChain using message history and prompt templates, then upgrade to a full RAG-powered Q&A chatbot that remembers past turns.

## Lectures 1 & 2 — Message History and MessagesPlaceholder

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenAI(model='gpt-4o')
store = {}

def get_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

prompt = ChatPromptTemplate.from_messages([
    ('system', 'You are a helpful assistant.'),
    MessagesPlaceholder('history'),   # injected at runtime
    ('human', '{input}'),
])

chain = prompt | llm | StrOutputParser()
chatbot = RunnableWithMessageHistory(
    chain,
    get_history,
    input_messages_key='input',
    history_messages_key='history',
)

cfg = {'configurable': {'session_id': 'u1'}}
chatbot.invoke({'input': 'My name is Alice'}, config=cfg)
print(chatbot.invoke({'input': 'What is my name?'}, config=cfg))
```

## Lecture 3 — Trimming Chat History

```python
from langchain_core.messages import trim_messages

# Keep only last 10 messages to stay within context window
trimmer = trim_messages(
    max_tokens=1000,
    strategy='last',
    token_counter=llm,
    include_system=True,
)

trimmed_prompt = ChatPromptTemplate.from_messages([
    ('system', 'You are a helpful assistant.'),
    MessagesPlaceholder('history'),
    ('human', '{input}'),
])

# Add trimmer before the prompt in the chain
from langchain_core.runnables import RunnablePassthrough

chain = (
    RunnablePassthrough.assign(history=lambda x: trimmer.invoke(x['history']))
    | trimmed_prompt
    | llm
    | StrOutputParser()
)
```

## Lecture 4 — RAG Chatbot with Message History

```python
# Combine retriever + memory in one chain
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_history_aware_retriever

# Step 1: History-aware retriever reformulates query with context
history_aware_retriever = create_history_aware_retriever(
    llm, retriever, contextualize_q_prompt
)

# Step 2: Stuff docs + answer prompt
qa_chain = create_stuff_documents_chain(llm, qa_prompt)

# Step 3: Full RAG chain
rag_chain = create_retrieval_chain(history_aware_retriever, qa_chain)
with_memory = RunnableWithMessageHistory(
    rag_chain,
    get_history,
    input_messages_key='input',
    history_messages_key='chat_history',
    output_messages_key='answer',
)
```
