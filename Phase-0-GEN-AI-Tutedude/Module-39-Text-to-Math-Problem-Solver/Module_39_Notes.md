# Module 39: Text to Math Problem Solver

Build an agent that takes natural language math problems, breaks them into steps using LLM reasoning, evaluates expressions with Python, and returns a step-by-step solution.

## Lecture 1 — Getting Started with Text to Math App

```bash
pip install langchain langchain-openai numexpr streamlit
```

Tools the agent will use:

```python
from langchain.tools import Tool
from langchain_experimental.tools import PythonREPLTool
import math, numexpr

def evaluate_math(expression: str) -> str:
    try:
        result = numexpr.evaluate(expression)
        return str(result)
    except Exception as e:
        return f'Error: {e}'

math_tool = Tool(
    name='Calculator',
    func=evaluate_math,
    description='Evaluates mathematical expressions. Input: valid math expression string.',
)

python_tool = PythonREPLTool()  # runs Python code for complex maths
```

## Lecture 2 — Creating Agent and Session State

```python
import streamlit as st
from langchain_openai import ChatOpenAI
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub

llm = ChatOpenAI(model='gpt-4o', temperature=0)
tools = [math_tool, python_tool]
prompt = hub.pull('hwchase17/react')   # standard ReAct prompt

agent = create_react_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# Streamlit UI with session state
st.title('Math Problem Solver')
if 'history' not in st.session_state:
    st.session_state.history = []

problem = st.text_area('Enter a math problem:', height=100)
if st.button('Solve'):
    with st.spinner('Solving...'):
        result = executor.invoke({'input': problem})
    st.session_state.history.append({'q': problem, 'a': result['output']})
    st.success(result['output'])

if st.session_state.history:
    st.subheader('History')
    for item in reversed(st.session_state.history):
        st.write(f'Q: {item["q"]}')
        st.write(f'A: {item["a"]}')
        st.divider()
```
