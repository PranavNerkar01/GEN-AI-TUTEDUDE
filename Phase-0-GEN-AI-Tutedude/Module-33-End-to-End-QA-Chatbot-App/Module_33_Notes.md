# Module 33: End-to-End Q&A ChatBot Gen AI App

Build a complete Streamlit Q&A chatbot app supporting both OpenAI (cloud) and Ollama (local) models — with environment management and a polished UI.

## Lecture 1 — Setup

`.env`:

```text
OPENAI_API_KEY=sk-...

pip install langchain langchain-openai langchain-community
pip install streamlit python-dotenv
```

Project structure:

```text
app.py
.env
requirements.txt
```

## Lecture 2 — OpenAI Application

`app.py` (OpenAI variant):

```python
import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

st.title('Q&A ChatBot')
model_name = st.selectbox('Model', ['gpt-4o', 'gpt-4o-mini', 'gpt-3.5-turbo'])
temperature = st.slider('Temperature', 0.0, 1.0, 0.7)

prompt = ChatPromptTemplate.from_messages([
    ('system', 'You are a helpful assistant.'),
    ('human', '{question}'),
])

chain = prompt | ChatOpenAI(model=model_name, temperature=temperature) | StrOutputParser()

question = st.text_input('Ask a question:')
if st.button('Submit') and question:
    with st.spinner('Thinking...'):
        st.write(chain.invoke({'question': question}))
```

## Lecture 3 — Ollama Open Source Model

Switch to a local Ollama model — no API cost:

```python
from langchain_community.llms import Ollama

model_name = st.selectbox('Model', ['llama3', 'phi3', 'gemma2'])
chain = prompt | Ollama(model=model_name) | StrOutputParser()
```

All else is identical — model-agnostic LCEL syntax.
