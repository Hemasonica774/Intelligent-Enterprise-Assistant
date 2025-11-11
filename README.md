# SIH1706 — Intelligent Enterprise Assistant: Enhancing Organizational Efficiency through AI-driven Chatbot Integration

## Executive Summary

This project implements a secure, scalable AI-driven chatbot for a large public sector organization. The assistant handles HR, IT support, company events and other organizational queries; supports document upload + processing (extract, summarize, keyword extraction); supports 2FA via email OTP; filters profanity using a system dictionary; and is built to serve a minimum of 5 concurrent users with <5s response-time targets for normal queries.

This document contains design, architecture, code, sample data, deployment notes, and instructions to demonstrate the system in a Colab/local environment.

---

## Features (deliverables)

1. Chatbot capable of answering employee queries using retrieval-augmented generation (RAG).
2. Document processing: extract text from PDF/DOCX, summarize, and extract keywords.
3. Profanity/bad-language filter based on a configurable dictionary.
4. 2FA via email OTP at login or before document upload / sensitive operations.
5. Scalable backend using FastAPI + Uvicorn/Gunicorn, async endpoints.
6. Vector search using `faiss` or `chromadb` (we provide FAISS-based example).
7. Frontend demo (single-page HTML + JS) that mimics an internal portal.

---

## High-Level Architecture

```
[User Browser] <--HTTPS--> [Nginx/Load Balancer] --> [FastAPI App (ASGI)] --> [Model Inference / RAG Service]
                                                    |--> [FAISS Vector Store (disk-backed)]
                                                    |--> [Redis cache & session store]
                                                    |--> [SMTP Email Service (for OTP)]
                                                    |--> [Persistent storage (S3 or local) for uploaded docs]
```

Key components:

* **Frontend**: Simple SPA to send queries, upload documents, display answers.
* **Backend (FastAPI)**: Authentication (2FA), session management, profanity filter, document ingestion, summarization & extraction endpoints, RAG query endpoints.
* **Vector Store (FAISS)**: Embeddings for knowledge documents and uploaded docs to support retrieval.
* **NLP Models**: Sentence-Transformers for embeddings; a small summarization model (T5-small or `google/pegasus`) or `facebook/bart-large-cnn` for summarization; optional GPT-style model for generation if allowed.
* **Email Service**: SMTP (Gmail/Office365) or transactional email provider.
* **Monitoring**: Prometheus/Grafana for latency and throughput.

---

## Tech Stack (suggested)

* Python 3.10+
* FastAPI (backend)
* Uvicorn / Gunicorn for production
* sentence-transformers (`all-MiniLM-L6-v2`) for embeddings
* transformers (`t5-small` or `facebook/bart-large-cnn`) for summarization
* faiss-cpu (index) or ChromaDB / Milvus for production
* Redis for caching/session
* PostgreSQL or SQLite for metadata
* PyPDF2 / python-docx for document parsing
* SMTP for email OTP
* Docker for containerization

---

## Requirements (requirements.txt)

```text
fastapi
uvicorn[standard]
transformers
sentence-transformers
faiss-cpu
python-multipart
PyPDF2
python-docx
aiofiles
pydantic
email-validator
redis
python-jose[cryptography]
passlib[bcrypt]
requests
nltk
scikit-learn
```

---

## Setup and Quick Demo (local / Colab notes)

1. Clone repo (we'll include files below in this doc).
2. Create virtualenv and `pip install -r requirements.txt`.
3. Run `uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload` for development.
4. Open `frontend/index.html` and test interactions.

**Colab**: You can run the model parts (embeddings + summarization) inside Colab to test. See `notebooks/demo_embeddings_and_summarization.ipynb` (instructions included at the end).

---

## Code — Backend (FastAPI)

> File: `app/main.py`

```python
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, EmailStr
import aiofiles, uuid, os, time, asyncio
from typing import List

# local modules (defined later in this doc)
from app.auth import generate_otp, verify_otp, create_jwt, verify_jwt
from app.docproc import extract_text_from_file, summarize_text, extract_keywords
from app.rag import RAGSearch
from app.profanity import contains_profanity

app = FastAPI(title='SIH1706 Enterprise Assistant')

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)

# initialize RAG search (loads FAISS index and embedding model)
rag = RAGSearch(index_path='./data/faiss_index', embed_model_name='sentence-transformers/all-MiniLM-L6-v2')

class LoginRequest(BaseModel):
    email: EmailStr

class OTPRequest(BaseModel):
    email: EmailStr
    otp: str

@app.post('/auth/request-otp')
async def request_otp(req: LoginRequest):
    otp = generate_otp(req.email)
    # send OTP via email asynchronously (implementation in app.auth)
    await asyncio.to_thread(lambda: generate_otp(req.email))
    return {'detail': 'OTP sent to email'}

@app.post('/auth/verify-otp')
async def verify_otp_endpoint(req: OTPRequest):
    ok = verify_otp(req.email, req.otp)
    if not ok:
        raise HTTPException(401, 'Invalid OTP')
    token = create_jwt({'sub': req.email})
    return {'access_token': token}

@app.post('/upload-document')
async def upload_document(file: UploadFile = File(...), token: str = Form(...)):
    # validate JWT
    user = verify_jwt(token)
    if contains_profanity(file.filename):
        raise HTTPException(400, 'Filename contains forbidden words')

    uid = str(uuid.uuid4())
    filepath = f'./uploads/{uid}_{file.filename}'
    os.makedirs('./uploads', exist_ok=True)
    async with aiofiles.open(filepath, 'wb') as out:
        content = await file.read()
        await out.write(content)

    text = extract_text_from_file(filepath)
    summary = summarize_text(text)
    keywords = extract_keywords(text)

    # add to vector store
    rag.add_document(doc_id=uid, text=text, metadata={'filename': file.filename, 'uploader': user})

    return {'id': uid, 'summary': summary, 'keywords': keywords}

class QueryRequest(BaseModel):
    query: str
    token: str

@app.post('/query')
async def query_endpoint(req: QueryRequest):
    # check profanity first
    if contains_profanity(req.query):
        return {'answer': 'Your query contains language that is not allowed.'}

    # RAG search with smallest latency (embedding -> retrieve -> answer generation)
    start = time.time()
    hits = rag.search(req.query, top_k=5)
    # RAG can return either an extractive answer (best) or use a small generator
    answer = rag.generate_answer(req.query, hits)
    latency = time.time() - start
    return {'answer': answer, 'latency': latency, 'sources': [h['id'] for h in hits]}

```

Notes: helper modules (`auth`, `docproc`, `rag`, `profanity`) are included below.

---

## Code — Auth (OTP & JWT)

> File: `app/auth.py`

```python
import random, smtplib, time
from email.message import EmailMessage
from jose import jwt

SECRET = 'change-this-secret-in-prod'
OTP_STORE = {}  # In-memory dict {email: (otp, expiry_ts)} -- use redis in prod

def generate_otp(email, ttl=300):
    otp = f"{random.randint(100000,999999)}"
    OTP_STORE[email] = (otp, time.time() + ttl)
    # send email (simplified)
    send_email(email, 'Your OTP', f'Your OTP is {otp}. It is valid for {ttl//60} minutes.')
    return otp

def verify_otp(email, otp):
    if email not in OTP_STORE:
        return False
    expected, expiry = OTP_STORE[email]
    if time.time() > expiry:
        del OTP_STORE[email]
        return False
    if expected == otp:
        del OTP_STORE[email]
        return True
    return False

# JWT helpers
def create_jwt(payload, expires_in=3600):
    to_encode = payload.copy()
    to_encode['exp'] = int(time.time()) + expires_in
    token = jwt.encode(to_encode, SECRET, algorithm='HS256')
    return token

def verify_jwt(token):
    try:
        payload = jwt.decode(token, SECRET, algorithms=['HS256'])
        return payload.get('sub')
    except Exception:
        raise Exception('Invalid token')

# Minimal email sending function (configure SMTP in env)
SMTP_USER = 'youremail@example.com'
SMTP_PASS = 'app-password-or-smtp-pass'
SMTP_HOST = 'smtp.example.com'
SMTP_PORT = 587

def send_email(to_email, subject, content):
    msg = EmailMessage()
    msg['Subject'] = subject
    msg['From'] = SMTP_USER
    msg['To'] = to_email
    msg.set_content(content)
    with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as s:
        s.starttls()
        s.login(SMTP_USER, SMTP_PASS)
        s.send_message(msg)
```

> **Security note**: For production, store secrets in env variables or secret manager. Use rate-limiting to avoid OTP abuse.

---

## Code — Profanity Filter

> File: `app/profanity.py`

```python
# simple profanity filter based on word list
BAD_WORDS = set([w.strip().lower() for w in open('data/bad_words.txt').read().splitlines() if w.strip()])

import re

def contains_profanity(text: str) -> bool:
    text_low = text.lower()
    tokens = re.findall(r"\w+", text_low)
    for t in tokens:
        if t in BAD_WORDS:
            return True
    return False
```

Include a `data/bad_words.txt` file with banned words (organisationally curated). In production, consider fuzzy matching and leetspeak normalization.

---

## Code — Document Processing

> File: `app/docproc.py`

```python
from PyPDF2 import PdfReader
from docx import Document
from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
nltk.download('punkt')

# load summarizer (use a smaller model to keep latency low)
SUMMARIZER = pipeline('summarization', model='t5-small', tokenizer='t5-small', device=-1)


def extract_text_from_file(path: str) -> str:
    if path.endswith('.pdf'):
        reader = PdfReader(path)
        text = '\n'.join([p.extract_text() or '' for p in reader.pages])
        return text
    elif path.endswith('.docx'):
        doc = Document(path)
        text = '\n'.join(p.text for p in doc.paragraphs)
        return text
    else:
        # fallback: try reading raw
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()


def summarize_text(text: str, max_length=150):
    # chunk text for long docs
    if len(text.split()) < 200:
        out = SUMMARIZER(text, max_length=max_length, min_length=30, do_sample=False)
        return out[0]['summary_text']
    # chunking approach
    sentences = nltk.sent_tokenize(text)
    chunks = []
    cur = ''
    for s in sentences:
        if len(cur.split()) + len(s.split()) > 200:
            chunks.append(cur)
            cur = s
        else:
            cur += ' ' + s
    if cur:
        chunks.append(cur)
    summaries = [SUMMARIZER(c, max_length=120, min_length=20, do_sample=False)[0]['summary_text'] for c in chunks]
    return ' '.join(summaries)


def extract_keywords(text: str, top_k=10):
    vec = TfidfVectorizer(stop_words='english', max_features=5000)
    X = vec.fit_transform([text])
    scores = dict(zip(vec.get_feature_names_out(), X.toarray().flatten()))
    items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [k for k,v in items[:top_k]]
```

Notes: summarizer model `t5-small` is used here for latency; for better quality consider `facebook/bart-large-cnn` or a hosted LLM for generation.

---

## Code — RAG: Embeddings + FAISS

> File: `app/rag.py`

```python
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import os

class RAGSearch:
    def __init__(self, index_path='./data/faiss_index', embed_model_name='sentence-transformers/all-MiniLM-L6-v2'):
        self.embed_model = SentenceTransformer(embed_model_name)
        self.index_path = index_path
        self.id_to_meta = {}  # map integer idx -> metadata
        os.makedirs(index_path, exist_ok=True)
        self.index_file = os.path.join(index_path, 'faiss.index')
        self.meta_file = os.path.join(index_path, 'meta.npy')

        if os.path.exists(self.index_file):
            self.index = faiss.read_index(self.index_file)
            self.id_to_meta = np.load(self.meta_file, allow_pickle=True).item()
            self.next_id = max(self.id_to_meta.keys()) + 1
        else:
            # we'll create an index on the fly (512 dims depend on model)
            emb_dim = self.embed_model.get_sentence_embedding_dimension()
            self.index = faiss.IndexFlatIP(emb_dim)
            self.next_id = 0

    def add_document(self, doc_id: str, text: str, metadata: dict):
        vec = self.embed_model.encode([text], convert_to_numpy=True)
        faiss.normalize_L2(vec)
        self.index.add(vec)
        self.id_to_meta[self.next_id] = {'id': doc_id, 'meta': metadata, 'text': text}
        self.next_id += 1
        faiss.write_index(self.index, self.index_file)
        np.save(self.meta_file, self.id_to_meta)

    def search(self, query: str, top_k=5):
        qv = self.embed_model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(qv)
        D, I = self.index.search(qv, top_k)
        hits = []
        for score, idx in zip(D[0], I[0]):
            if idx == -1:
                continue
            meta = self.id_to_meta.get(int(idx), {})
            hits.append({'id': meta.get('id'), 'score': float(score), 'text': meta.get('text')})
        return hits

    def generate_answer(self, query: str, hits):
        # simple extractive answer: return top hit text with small context
        if not hits:
            return "I couldn't find information in the knowledge base. Please upload a relevant document or contact HR/IT."
        # concatenate top 3 hits and run a light summarizer or simple rule
        context = ' '.join([h['text'] for h in hits[:3]])
        # for low-latency, extract the sentence with highest lexical overlap
        from collections import Counter
        qtokens = set(query.lower().split())
        sentences = context.split('.')
        best_sent = max(sentences, key=lambda s: len(qtokens.intersection(set(s.lower().split()))))
        answer = best_sent.strip()
        if not answer:
            # fallback: return truncated context
            answer = (context[:500] + '...') if len(context) > 500 else context
        return answer
```

Notes: FAISS IndexFlat is in-memory but saved to disk. For production, use an IVF index or vector DB.

---

## Frontend (Minimal demo)

> File: `frontend/index.html`

```html
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Enterprise Assistant — Demo</title>
  <style>body{font-family:Arial;max-width:720px;margin:20px auto;} .chat{border:1px solid #ddd;padding:10px;border-radius:6px;} .msg{margin:8px 0}</style>
</head>
<body>
  <h2>Enterprise Assistant — Demo</h2>
  <div>
    <label>Email: <input id="email" type="email" /></label>
    <button id="reqotp">Request OTP</button>
    <input id="otp" placeholder="enter otp" />
    <button id="verify">Verify</button>
  </div>

  <div class="chat">
    <div id="conversation"></div>
    <input id="query" placeholder="Ask about HR, IT or upload a document" style="width:70%" />
    <button id="send">Send</button>
  </div>

<script>
let token = null;

document.getElementById('reqotp').onclick = async ()=>{
  const email = document.getElementById('email').value;
  await fetch('/auth/request-otp',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({email})});
  alert('OTP requested — check email');
}

document.getElementById('verify').onclick = async ()=>{
  const email = document.getElementById('email').value;
  const otp = document.getElementById('otp').value;
  const res = await fetch('/auth/verify-otp',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({email,otp})});
  const data = await res.json(); token = data.access_token; alert('Verified');
}

document.getElementById('send').onclick = async ()=>{
  const q = document.getElementById('query').value;
  const res = await fetch('/query',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:q, token})});
  const data = await res.json();
  const conv = document.getElementById('conversation');
  conv.innerHTML += `<div class="msg"><b>You:</b> ${q}</div>`;
  conv.innerHTML += `<div class="msg"><b>Assistant:</b> ${data.answer} <i style='font-size:10px'>(latency: ${data.latency?.toFixed(2)}s)</i></div>`;
}
</script>
</body>
</html>
```

**Note**: For the demo to work, host `frontend/` files and ensure CORS or reverse proxy are configured.

---

## Dockerfile (suggested)

```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir -r requirements.txt
EXPOSE 8000
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8000","--workers","1"]
```

For production users, run multiple Gunicorn worker processes and place Nginx/load-balancer in front.

---

## Scalability & Performance (how to satisfy 5 concurrent users and <5s latency)

1. **Model choice**: Use small, fast embedding models (`all-MiniLM-L6-v2`) and small summarizers (`t5-small`) to reduce latency.
2. **Caching**: Cache frequent queries and embedding vectors in Redis. Use LRU cache for summarization of same docs.
3. **Async I/O**: Use async file I/O and model inference in background workers if necessary.
4. **Batching**: Batch embedding requests where possible.
5. **Index selection**: Use FAISS IVFFlat for large datasets; in-memory flat index is fine for small KBs and 5 concurrent users.
6. **Horizontal scaling**: Containerize and run several instances behind a load balancer.
7. **Monitoring**: Monitor 95th percentile latency and tune model sizes.

Estimated latency breakdown (typical):

* Embedding query: 50–200 ms (small models)
* FAISS search: <50 ms
* Answer generation/extraction: 100–500 ms (extractive) or 1–3s (summarization)
* Total: typically <2s for extractive retrieval answers; summarization may approach 3–4s.

---

## Security Considerations

* 2FA via email OTP (shown) — use rate limits and expiry.
* HTTPS required in production.
* Store secrets in environment variables.
* Input sanitization for uploaded files; scan for malware.
* Logging & access controls (RBAC) for document access.
* Profanity filter configurable and maintained by sysadmins.

---

## Test Data / Sample Documents

Include a sample 8-page policy PDF (`sample_hr_policy.pdf`) in `/sample_docs/`. Also include `sample_faqs.json` containing common Q&A pairs for HR and IT.

Example `sample_faqs.json`:

```json
[
  {"q":"How do I apply for leave?","a":"Use the HR portal > Leaves. You'll need your employee id and approver details."},
  {"q":"How to reset my workstation password?","a":"Contact IT via the ticketing system or use the self-service password reset link."}
]
```

Load `sample_faqs.json` into the RAG index at startup to give instant answers.

---

## Evaluation Plan & Metrics

* **Accuracy**: Human-evaluated top-3 responses on 100 queries. Target > 85% correct intent match.
* **Latency**: 95th percentile < 5 seconds for standard queries.
* **Scalability**: Support 5 concurrent users — test with `ab` or `locust` for concurrency.
* **Security**: OTP expiration test, brute-force protection.

---

## How to Demonstrate for Hackathon (short script)

1. Start backend and load sample_faqs and sample_documents into the vector store.
2. Show login via email OTP.
3. Ask HR and IT sample queries and show low-latency responses.
4. Upload an 8-page policy PDF and show extraction, summarization, and keywords.
5. Try a banned-word query to show profanity filter.
6. Show load test (5 parallel users) using a simple script and show latency metrics.

---

## Extensions & Future Work

* Integrate with corporate SSO (SAML/OAuth2) instead of email OTP.
* Use hosted LLMs (OpenAI, Anthropic) for improved generation quality.
* Add multimodal support for images and scanned documents (OCR with Tesseract).
* Add role-based access control and audit logging.

---

## Demo Notebook (Colab) — embeddings & summarization quick test

> File: `notebooks/demo_embeddings_and_summarization.ipynb`

This notebook installs `sentence-transformers`, loads `all-MiniLM-L6-v2`, encodes a sample policy text, performs a small FAISS search, and runs `t5-small` summarization. Use this notebook to demo model parts without running full backend.

(Notebook content: short cells installing packages, loading models, running example.)

---

## Deliverables included in this package (file list)

* `app/` (backend code: main.py, auth.py, rag.py, docproc.py, profanity.py)
* `frontend/index.html`
* `requirements.txt`
* `Dockerfile`
* `sample_docs/sample_hr_policy.pdf` (8 pages)
* `data/bad_words.txt`
* `sample_faqs.json`
* `notebooks/demo_embeddings_and_summarization.ipynb`

---

## Final Notes & Next Steps

1. Replace placeholder secrets before demo.
2. Curate `sample_faqs.json` with 50–100 representative Q&As from HR and IT.
3. For higher concurrency or production-readiness, move vector store to managed DB (Chroma/Milvus) and use GPU inference or a hosted LLM.

Good luck with SIH1706 — if you want, I can:

* generate full repository files and a ready-to-run Docker Compose manifest,
* create the Colab notebook cells with runnable code,
* craft the 3-minute video script and slide deck for submission.

---

*End of document.*
