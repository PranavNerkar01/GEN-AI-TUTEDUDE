# Module 43: Deployment of Gen AI Apps

Deploy your Streamlit Gen AI apps to the cloud — either Streamlit Cloud (easiest) or Hugging Face Spaces (free, GPU available). Both are free-tier and take under 10 minutes.

## Lecture 1 — Deployment in Streamlit Cloud

### Step 1: Prepare your repository

File structure needed:

```text
myapp/
├── app.py              <- must be named app.py
├── requirements.txt    <- all pip dependencies
└── .gitignore          <- include .env
```

`requirements.txt` example:

```text
langchain==0.2.0
langchain-openai==0.1.0
langchain-community==0.2.0
streamlit==1.35.0
python-dotenv==1.0.0
```

### Step 2: Push to GitHub

```bash
git init && git add . && git commit -m 'deploy'
git remote add origin https://github.com/USER/REPO.git
git push origin main
```

### Step 3: Deploy

1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Sign in with GitHub
3. New app → select repo, branch (`main`), file (`app.py`)
4. Advanced settings → add secrets (API keys)

```text
OPENAI_API_KEY = 'sk-...'
GROQ_API_KEY   = 'gsk-...'
```

5. Deploy → live at `https://user-appname-xxx.streamlit.app`

In `app.py`, access secrets via `st.secrets`:

```python
import os
os.environ['OPENAI_API_KEY'] = st.secrets['OPENAI_API_KEY']
```

## Lecture 2 — Deployment in Hugging Face Spaces

Hugging Face Spaces: free hosting with optional GPU access.

### Step 1: Create a Space

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space)
2. Choose SDK: Streamlit (or Gradio)
3. Set hardware: CPU Basic (free) or T4 GPU (paid)

### Step 2: File structure

```text
myspace/
├── app.py
├── requirements.txt
└── README.md   <- Space card (optional)
```

### Step 3: Add secrets

Space Settings → Variables and Secrets

```text
Name: OPENAI_API_KEY  Value: sk-...
```

### Step 4: Push via git

```bash
git clone https://huggingface.co/spaces/USERNAME/SPACE_NAME
# copy your files in
git add . && git commit -m 'add app'
git push
```

Access secrets in code (same as environment variables):

```python
import os
api_key = os.environ.get('OPENAI_API_KEY')
```

App live at: `https://huggingface.co/spaces/USERNAME/SPACE_NAME`

| Platform | Free tier | GPU | Best for |
| --- | --- | --- | --- |
| Streamlit Cloud | Yes — unlimited public apps | No | Quick demos, LLM apps without heavy compute |
| Hugging Face Spaces | Yes — CPU basic | Yes (paid) | ML apps, models requiring GPU inference |
| Render / Railway | Limited free | No | FastAPI backends, REST API deployment |
