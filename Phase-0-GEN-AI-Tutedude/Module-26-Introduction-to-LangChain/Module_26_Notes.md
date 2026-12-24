# Module 26: Introduction to LangChain for Generative AI

## Lectures Covered

- Lecture 1 — Getting Started with LangChain
- Lecture 2 — Why LangChain and Its Benefits

## Lecture 1: Getting Started with LangChain

LangChain is an open-source Python (and JavaScript) framework that makes it easy to build LLM-powered applications. Rather than writing boilerplate code to call APIs, manage prompts, and chain steps together, LangChain provides ready-made components for all of these.

### What Problem Does LangChain Solve?

Building with LLMs in raw form requires handling many concerns:

- **Prompt construction** — formatting system messages, history, and user input correctly.
- **LLM API calls** — managing keys, retries, streaming, and model selection.
- **Chaining steps** — feeding the output of one step as the input to the next.
- **Memory** — storing conversation history so the model maintains context.
- **Retrieval** — fetching relevant documents from a database to inject into the prompt.
- **Agents** — letting the model decide which tools to call and in what order.

> **💡 LangChain in one sentence**
>
> LangChain is the glue layer between your application and the LLM, providing modular, composable components for prompts, models, memory, retrieval, chains, and agents — so you build products, not boilerplate.

### Installation and Setup

```bash
# Install core LangChain + OpenAI integration
pip install langchain langchain-openai langchain-community
pip install python-dotenv   # for managing API keys
```

`.env` file (never commit this to GitHub):

```text
OPENAI_API_KEY=sk-...
```

Load in Python:

```python
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv('OPENAI_API_KEY')
```

### Core LangChain Components

| Component | What It Does | Example |
| --- | --- | --- |
| Models (LLMs / Chat) | Wrappers around OpenAI, Anthropic, Ollama, HuggingFace | `ChatOpenAI`, `OllamaLLM` |
| Prompts | `PromptTemplate`, `ChatPromptTemplate` — reusable prompt builders | Fill variables into templates |
| Output Parsers | Convert raw LLM text to structured types | `StrOutputParser`, `JsonOutputParser` |
| Chains (LCEL) | Pipe components together with `\|` operator | `prompt \| llm \| parser` |
| Memory | Store and retrieve conversation history | `ConversationBufferMemory` |
| Retrievers / VectorDB | Fetch relevant docs from a knowledge base | FAISS, Chroma + RAG |
| Agents & Tools | LLM decides which tool to call next | Calculator, web search, SQL |

## Lecture 2: Why LangChain and Its Benefits

LangChain is not the only way to use LLMs, but it is the most widely adopted framework in the industry because it abstracts the hardest engineering problems and lets developers focus on product logic.

### LangChain vs Raw API Calls

| Task | Raw OpenAI API | LangChain |
| --- | --- | --- |
| Simple completion | 5-10 lines of requests code | 2-3 lines |
| Prompt templates | Manual f-string formatting | `PromptTemplate` with variables |
| Multi-step chains | Manual variable passing | `prompt \| llm \| parser` pipeline |
| Conversation memory | Manually append messages list | `ConversationBufferMemory` |
| RAG pipeline | ~100 lines (embed, store, retrieve, format) | ~20 lines |
| Switching LLM | Rewrite all API calls | Change one class name |
| Streaming output | Custom SSE handling | `.stream()` on any chain |

### Key Benefits

- **Model agnostic:** Switch between OpenAI, Anthropic, Google, Ollama, HuggingFace by changing one line.
- **LCEL (LangChain Expression Language):** Chain components with `|` — readable, composable, supports streaming and async.
- **Massive ecosystem:** 200+ integrations: vector DBs, document loaders, tools, retrievers.
- **Production ready:** LangSmith for tracing/debugging, LangServe for API deployment, LangGraph for agents.
- **Community:** Largest LLM framework community; actively maintained; extensive documentation.

### When NOT to Use LangChain

> **💡 LangChain adds abstraction overhead**
>
> Simple single-prompt app: raw OpenAI API is simpler and more transparent.
> Maximum control needed: LangChain's abstractions can obscure what is happening.
> Very high performance: direct API calls have lower latency than the LangChain wrapper.
> Rule of thumb: use LangChain when you need chains, memory, RAG, or agents.

### LangChain Ecosystem Overview

| Package | Purpose |
| --- | --- |
| `langchain` | Core abstractions: chains, memory, agents, retrievers |
| `langchain-openai` | OpenAI-specific integrations (`ChatOpenAI`, `OpenAIEmbeddings`) |
| `langchain-community` | Community-contributed integrations (Ollama, HuggingFace, FAISS) |
| `langchain-core` | Base interfaces and LCEL primitives |
| `langgraph` | Graph-based stateful agent orchestration |
| `langserve` | Deploy LangChain chains as REST APIs (FastAPI-based) |
| `langsmith` | Observability: trace, debug, evaluate LLM app runs |
