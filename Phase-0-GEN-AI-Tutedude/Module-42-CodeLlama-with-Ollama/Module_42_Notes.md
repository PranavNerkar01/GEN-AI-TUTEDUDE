# Module 42: Working with CodeLlama via Ollama

Run Meta's CodeLlama locally with Ollama for code generation, explanation, debugging, and completion — all free, private, and offline.

## Lecture 1 — Getting Started with CodeLlama

Pull CodeLlama models via Ollama CLI:

```bash
ollama pull codellama          # 7B base, ~4 GB
ollama pull codellama:13b      # 13B, ~8 GB — better quality
ollama pull codellama:code     # code-only variant
```

Test in terminal:

```bash
ollama run codellama 'Write a Python function to check if a number is prime'
```

Python — LangChain integration:

```python
from langchain_community.llms import Ollama

llm = Ollama(model='codellama')
print(llm.invoke('Write a Python quicksort function.'))
```

## Lecture 2 — Creating the CodeLlama Application

```python
import streamlit as st
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

st.title('CodeLlama Code Assistant')

task = st.selectbox('Task', ['Generate', 'Explain', 'Debug', 'Convert'])
language = st.selectbox('Language', ['Python', 'JavaScript', 'SQL', 'Java'])

prompts = {
    'Generate': 'Write a {language} function for: {code}',
    'Explain': 'Explain this code step by step:\n{code}',
    'Debug': 'Find and fix bugs in this code, explain each fix:\n{code}',
    'Convert': 'Convert this code to {language}:\n{code}',
}

llm = Ollama(model='codellama')
chain = ChatPromptTemplate.from_template(prompts[task]) | llm | StrOutputParser()

code_input = st.text_area('Enter your code or description:', height=200)
if st.button('Run') and code_input:
    with st.spinner('CodeLlama thinking...'):
        result = chain.invoke({'code': code_input, 'language': language})
    st.code(result, language=language.lower())
```
