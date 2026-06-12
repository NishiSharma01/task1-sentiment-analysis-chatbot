# System Architecture - Sentiment Analysis Chatbot

This document details the system design, processing pipelines, and data flow of the Sentiment & Empathy Chatbot.

## Design Flow Diagram

The following Mermaid diagram maps the request/response lifecycle:

```mermaid
graph TD
    User([User Input]) --> App[Streamlit Web UI: app.py]
    
    subgraph Core Processing Pipeline
        App --> Analyzer[Sentiment Analyzer: utils/sentiment_analyzer.py]
        Analyzer --> Load{HF Model Loaded?}
        
        Load -- Yes --> Roberta[RoBERTa Pipeline: cardiffnlp/twitter-roberta-base-sentiment-latest]
        Load -- No/Error --> Lexicon[Lexicon Fallback Engine: Rule-Based]
        
        Roberta --> Format[Standardize Output Format]
        Lexicon --> Format
        
        Format --> SentimentData{Sentiment & Scores}
    end
    
    subgraph Empathy Engine
        SentimentData --> ResGen[Response Generator: utils/response_generator.py]
        ResGen --> Map[Map Templates & Custom Suffixes]
        Map --> BotReply[Final Empathy Response]
    end
    
    BotReply --> App
    App --> UpdateStats[Update Sidebar Stats & Chat History]
    App --> Render[Render Response & Gauge Metrics in Browser]
```

## System Components

1. **Frontend (Streamlit UI)**:
   - Provides a clean, double-column responsive interface.
   - Collects user inputs, shows interactive chatbot conversation, and displays side-by-side gauge metrics of positive, negative, and neutral confidence.
   - Holds stateful session history and allows users to export full conversation logs.

2. **Sentiment Analyzer Wrapper**:
   - Acts as a gateway to our NLP model.
   - Tries loading `cardiffnlp/twitter-roberta-base-sentiment-latest`, a model trained on 124M tweets, optimized for social/conversational sentiment analysis.
   - Implements a secondary fallback to native transformer pipelines and a tertiary local lexicon-based system to ensure high system availability (e.g. offline environments, limited CPU resources).

3. **Response Generator**:
   - Maps sentiment labels and confidence scores to a set of highly tailored empathetic templates.
   - Analyzes keyword overrides (like "hello", "tired", "sad") to give context-aware custom replies.
   - Appends contextual emotion multipliers based on extreme scores (>90%).
