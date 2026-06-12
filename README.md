# Sentiment Analysis & Empathy Chatbot 🤖💬

An interactive, internship-grade Python application built using **Streamlit** and **HuggingFace Transformers**. The chatbot uses a state-of-the-art RoBERTa model to classify user expressions into **Positive**, **Negative**, or **Neutral** sentiment in real-time, displaying confidence distributions and responding with empathetic and context-aware messages.

---

## 🌟 Key Features

1. **Real-time Sentiment Engine**: Performs 3-way sentiment classification (Positive/Negative/Neutral) using the pre-trained `cardiffnlp/twitter-roberta-base-sentiment-latest` model.
2. **Empathetic Response Generation**: Selects custom, dynamic responses and appends state-modifiers (e.g., highly excited/highly heavy warnings) based on sentiment scores.
3. **Session Dashboard & Metrics**:
   - Live confidence score gauges (rendered as dynamic progress bars).
   - Sidebar metric summaries for the active session (Total messages, Positive/Negative/Neutral counts).
4. **Session Log Exporter**: A sidebar option to export full conversation histories as CSV.
5. **High Reliability Fallback**: If the HuggingFace model download fails or the machine is offline, it gracefully falls back to a lexical-based custom parser to keep the chatbot functional.

---

## 📸 Screenshots

### Positive Sentiment Detected
![Positive Sentiment](screenshots/positive_sentiment_test.png)

### Negative Sentiment Detected
![Negative Sentiment](screenshots/negative_sentiment_test.png)

### Neutral Sentiment Detected
![Neutral Sentiment](screenshots/neutral_sentiment_test.png)

---

## 📁 Project Structure

```
task1-sentiment-analysis-chatbot/
├── app.py                      # Main Streamlit UI & Chat Dashboard
├── requirements.txt            # Python dependencies
├── README.md                   # Project Documentation
├── .gitignore                  # Git Ignore configuration
├── screenshots/                # Application interaction screenshots
│   ├── positive_sentiment_test.png
│   ├── negative_sentiment_test.png
│   └── neutral_sentiment_test.png
├── architecture/               # Architecture documents
│   └── diagram.md
├── tests/                      # Automated test suite
│   ├── __init__.py
│   └── test_analyzer.py
└── utils/                      # Core modules
    ├── __init__.py
    ├── sentiment_analyzer.py   # HuggingFace pipeline & sentiment score mapping
    └── response_generator.py   # Empathetic response dispatcher
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.10+
- Git

### Installation Steps

1. **Clone the repository:**
   ```bash
   git clone https://github.com/NishiSharma01/task1-sentiment-analysis-chatbot.git
   cd task1-sentiment-analysis-chatbot
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv .venv
   ```

3. **Activate the virtual environment:**
   * **Windows (PowerShell):**
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   * **macOS / Linux:**
     ```bash
     source .venv/bin/activate
     ```

4. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Running the App

Start the local development server:
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🧪 Running Tests

We use `pytest` for automated test suites:
```bash
pytest tests/
```
All unit tests verify sentiment lexical parses, fallback engines, custom greeting triggers, and core response configurations.
