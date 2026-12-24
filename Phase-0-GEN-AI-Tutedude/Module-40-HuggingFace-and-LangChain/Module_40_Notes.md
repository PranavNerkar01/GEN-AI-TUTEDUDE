# Module 40: HuggingFace and LangChain Integration

Use HuggingFace models (both hosted via Inference API and local via pipeline) directly in LangChain chains — a free, open-source alternative to OpenAI.

## Lecture 1 — Getting Started with HuggingFace Models

```bash
pip install langchain langchain-huggingface transformers torch
```

`.env`:

```text
HUGGINGFACEHUB_API_TOKEN=hf_...
```

### HuggingFace Inference API (hosted, free tier)

```python
from langchain_huggingface import HuggingFaceEndpoint

llm = HuggingFaceEndpoint(
    repo_id='mistralai/Mistral-7B-Instruct-v0.2',
    temperature=0.7,
    max_new_tokens=256,
)
print(llm.invoke('What is LangChain?'))
```

### Local pipeline (runs on your machine)

```python
from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline

pipe = pipeline('text-generation', model='microsoft/phi-2', max_new_tokens=200, device=-1)  # -1=CPU, 0=GPU
local_llm = HuggingFacePipeline(pipeline=pipe)
print(local_llm.invoke('Explain neural networks briefly.'))
```

## Lecture 2 — ChatPromptTemplate with HuggingFace

```python
from langchain_huggingface import HuggingFaceEndpoint
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = HuggingFaceEndpoint(repo_id='mistralai/Mistral-7B-Instruct-v0.2')

# Note: some HF models expect specific instruction format
prompt = ChatPromptTemplate.from_messages([
    ('system', 'You are a helpful assistant.'),
    ('human', '{question}'),
])

chain = prompt | llm | StrOutputParser()
print(chain.invoke({'question': 'What is the difference between LSTM and GRU?'}))

# HuggingFace Embeddings (free, local)
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
vec = embeddings.embed_query('LangChain and HuggingFace')
print(f'Embedding dim: {len(vec)}')  # 384
```
