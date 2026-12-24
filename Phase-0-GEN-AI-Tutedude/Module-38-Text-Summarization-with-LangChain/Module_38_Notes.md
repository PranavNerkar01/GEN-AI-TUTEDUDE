# Module 38: Text Summarization with LangChain

Three summarisation strategies in LangChain — Stuff (simple), Map-Reduce (parallel), and Refine (iterative) — each suited to different document sizes and quality requirements.

## Lecture 1 — Basic Summarization with PromptTemplate

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenAI(model='gpt-4o')
chain = ChatPromptTemplate.from_template(
    'Summarize the following text in 3 bullet points:\n{text}'
) | llm | StrOutputParser()

summary = chain.invoke({'text': long_document})
```

## Lecture 2 — Stuff Summarization Chain

```python
from langchain.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import PyPDFLoader

docs = PyPDFLoader('report.pdf').load()

# Stuff: concatenate ALL docs into one prompt — best for short docs
stuff_chain = load_summarize_chain(llm, chain_type='stuff')
summary = stuff_chain.invoke({'input_documents': docs})
print(summary['output_text'])

# Custom stuff prompt
from langchain_core.prompts import PromptTemplate

custom = PromptTemplate.from_template(
    'Write a concise executive summary:\n\n{text}'
)
stuff_chain = load_summarize_chain(llm, chain_type='stuff', prompt=custom)
```

## Lecture 3 — Map-Reduce and Refine Chains

```python
# Map-Reduce: summarize each chunk independently, then combine
# Best for: long documents, parallelisable
mapreduce = load_summarize_chain(llm, chain_type='map_reduce')
summary = mapreduce.invoke({'input_documents': chunks})

# Refine: summarize first chunk, then iteratively update with each next chunk
# Best for: coherent narrative, sequential context matters
refine = load_summarize_chain(llm, chain_type='refine')
summary = refine.invoke({'input_documents': chunks})
```

### Comparison

| Strategy | Strength | Trade-off |
| --- | --- | --- |
| Stuff | Best quality | Limited by context window (~128K tokens max) |
| Map-Reduce | Scalable, parallel | Slight quality loss from disconnected chunks |
| Refine | High quality, sequential | Slowest (one LLM call per chunk) |
