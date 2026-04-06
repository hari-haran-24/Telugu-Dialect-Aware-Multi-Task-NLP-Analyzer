# Telugu Dialect-Aware Multi-Task NLP Analyzer

A production-ready Natural Language Processing pipeline for Telugu text analysis. This project takes pure Telugu Unicode text and performs four core tasks seamlessly:

1. **Dialect Classification** (Telangana, Coastal Andhra, Rayalaseema)
2. **Named Entity Recognition** (PERSON, LOCATION, ORGANIZATION)
3. **Offensive Content Detection** (Safe vs Offensive)
4. **Topic Classification** (Sports, Politics, Cinema, etc.)

## 🧠 Base Architecture

The core models are powered by `ai4bharat/indic-bert`, a highly performant ALBERT-based model pre-trained on the massive multilingual IndicCorp dataset. It provides dense semantic understanding for Telugu text making it perfect as the shared backbone.

We attach different task-specific Classification Heads (`SequenceClassification`, `TokenClassification`) for fine-tuning on downstream tasks.

## 📊 Dataset Ecosystem

* **Topic Classification**: Uses Telugu news classifications (or maps IndicCorp/HF datasets)
* **Toxic Detection**: Based on the HASOC 2021 Telugu dataset.
* **Dialect Classification**: Built on curated regional data points highlighting lexical and morphosyntactic variations.
* **NER**: Powered by AI4Bharat IndicNER (Naamapadam).

## 🚀 Setup & Execution

### 1. Requirements

Install required python dependencies:
```bash
pip install -r requirements.txt
```

### 2. Model Training (Optional, Fallbacks provided)

Code for training each task model is located in `backend/training/`:
```bash
python backend/training/train_topic.py
python backend/training/train_toxic.py
python backend/training/train_dialect.py
python backend/training/train_ner.py
```
*(Note: As training models requires GPUs and time, `inference.py` includes rule-based proxy fallbacks so the API works immediately out of the box).*

### 3. Start the Backend API

We use FastAPI for blazing-fast inference endpoints:
```bash
uvicorn backend.main:app --reload
```

The API will expose a `POST /analyze` endpoint at `http://127.0.0.1:8000/analyze`.

### 4. Run the Frontend UI

Simply open `frontend/index.html` in your web browser! (Or serve it using a lightweight server like `python -m http.server`)

## 💡 Frontend Features

* **Glassmorphism Design:** Modern aesthetic with a beautifully blurred background and glowing elements.
* **JSON driven API:** Smooth front-to-back RESTful communication.
* **Dynamic Highlight:** Toxicity alerts and multi-category highlights.
