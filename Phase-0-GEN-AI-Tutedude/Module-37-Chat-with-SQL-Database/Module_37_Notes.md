# Module 37: Chat with SQL DB using LangChain SQL Toolkit

Build a natural language interface to a SQL database. LangChain's SQL agent translates user questions into SQL queries, executes them, and returns human-readable answers.

## Lecture 1 — Storing Data in SQLite

```python
import sqlite3, pandas as pd

conn = sqlite3.connect('company.db')
df = pd.read_csv('employees.csv')
df.to_sql('employees', conn, if_exists='replace', index=False)
conn.commit()
conn.close()

# Verify
conn = sqlite3.connect('company.db')
print(pd.read_sql('SELECT * FROM employees LIMIT 5', conn))
```

## Lectures 2 & 3 — SQL Database Engine

```python
from langchain_community.utilities import SQLDatabase
from langchain_openai import ChatOpenAI

# Connect LangChain to the SQLite database
db = SQLDatabase.from_uri('sqlite:///company.db')
llm = ChatOpenAI(model='gpt-4o', temperature=0)

print(db.get_usable_table_names())  # ['employees', ...]
print(db.table_info)                # schema for context
```

## Lecture 4 — SQL Agent

```python
from langchain_community.agent_toolkits import create_sql_agent
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit

toolkit = SQLDatabaseToolkit(db=db, llm=llm)

agent = create_sql_agent(
    llm=llm,
    toolkit=toolkit,
    verbose=True,
    agent_type='openai-tools',
)

# Natural language -> SQL -> result -> English answer
r = agent.invoke('How many employees earn more than 80000?')
print(r['output'])

r = agent.invoke('List the top 5 highest paid employees')
print(r['output'])
```

The agent automatically:

1. Inspects schema
2. Writes SQL
3. Executes
4. Formats the answer
