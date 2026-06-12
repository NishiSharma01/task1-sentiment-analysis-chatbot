import os
from transformers import pipeline

# Global cache for the pipeline to avoid reloading
_analyzer = None

def get_analyzer():
    """
    Initializes and returns the HuggingFace sentiment analysis pipeline.
    Uses 'cardiffnlp/twitter-roberta-base-sentiment-latest' for 3-way classification.
    Gracefully falls back to default binary classification or a custom rule-based system.
    """
    global _analyzer
    if _analyzer is None:
        try:
            # CardiffNLP model is specialized in 3-way sentiment (Negative, Neutral, Positive)
            model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
            _analyzer = pipeline(
                "sentiment-analysis",
                model=model_name,
                tokenizer=model_name,
                top_k=None
            )
            print("Successfully loaded HuggingFace RoBERTa sentiment model.")
        except Exception as e:
            print(f"Error loading RoBERTa sentiment pipeline: {e}.")
            try:
                # Fallback 1: Try default pipeline which is typically SST-2 (binary)
                print("Attempting to load default HuggingFace sentiment pipeline...")
                _analyzer = pipeline("sentiment-analysis", top_k=None)
            except Exception as e2:
                # Fallback 2: Local rule-based analyzer (offline / environment issues)
                print(f"Failed to load any HuggingFace pipeline: {e2}. Using local rule-based fallback.")
                _analyzer = "fallback"
    return _analyzer

def fallback_analysis(text: str):
    """
    Lexicon-based sentiment analyzer as a fallback for offline or memory-restricted environments.
    """
    text_lower = text.lower()
    
    # Positive and negative lexical triggers
    pos_words = {
        "happy", "love", "great", "excellent", "awesome", "good", "nice", "enjoy", "wonderful", 
        "glad", "thanks", "thank", "pleased", "fantastic", "perfect", "brilliant", "delighted"
    }
    neg_words = {
        "sad", "bad", "hate", "terrible", "awful", "worst", "angry", "disappointed", "annoyed", 
        "fail", "error", "sorry", "hurt", "broke", "worry", "afraid", "depressed", "frustrated"
    }
    
    pos_count = sum(1 for w in pos_words if w in text_lower)
    neg_count = sum(1 for w in neg_words if w in text_lower)
    
    total = pos_count + neg_count
    
    if total == 0:
        return {
            "sentiment": "Neutral",
            "score": 1.0,
            "probabilities": {"Positive": 0.33, "Negative": 0.33, "Neutral": 0.34},
            "source": "fallback-lexicon"
        }
    
    # Calculate scores
    pos_prob = round(pos_count / total, 3)
    neg_prob = round(neg_count / total, 3)
    
    if pos_count > neg_count:
        return {
            "sentiment": "Positive",
            "score": pos_prob,
            "probabilities": {"Positive": pos_prob, "Negative": neg_prob, "Neutral": 0.0},
            "source": "fallback-lexicon"
        }
    elif neg_count > pos_count:
        return {
            "sentiment": "Negative",
            "score": neg_prob,
            "probabilities": {"Positive": pos_prob, "Negative": neg_prob, "Neutral": 0.0},
            "source": "fallback-lexicon"
        }
    else:
        return {
            "sentiment": "Neutral",
            "score": 0.5,
            "probabilities": {"Positive": 0.33, "Negative": 0.33, "Neutral": 0.34},
            "source": "fallback-lexicon"
        }

def analyze_sentiment(text: str):
    """
    Analyzes sentiment of text and returns label, score, and probability breakdown.
    """
    if not text or not text.strip():
        return {
            "sentiment": "Neutral",
            "score": 1.0,
            "probabilities": {"Positive": 0.33, "Negative": 0.33, "Neutral": 0.34},
            "source": "empty-input"
        }
        
    analyzer = get_analyzer()
    if analyzer == "fallback" or analyzer is None:
        return fallback_analysis(text)
    
    try:
        results = analyzer(text)
        # Results structure: [[{'label': '...', 'score': ...}, ...]]
        if isinstance(results[0], list):
            predictions = results[0]
        else:
            predictions = results
            
        prob_dict = {"Positive": 0.0, "Negative": 0.0, "Neutral": 0.0}
        top_label = "Neutral"
        top_score = 0.0
        
        for pred in predictions:
            label = pred['label'].lower()
            score = pred['score']
            
            # Map standard HuggingFace labels to our Positive, Negative, Neutral
            if 'pos' in label:
                prob_dict["Positive"] = round(score, 4)
            elif 'neg' in label:
                prob_dict["Negative"] = round(score, 4)
            elif 'neu' in label or 'label_1' in label: # cardiffnlp labels
                prob_dict["Neutral"] = round(score, 4)
            elif 'label_0' in label: # Default binary SST-2 labels mapping
                prob_dict["Negative"] = round(score, 4)
            elif 'label_2' in label:
                prob_dict["Positive"] = round(score, 4)
            
            if score > top_score:
                top_score = score
                if 'pos' in label or 'label_2' in label:
                    top_label = "Positive"
                elif 'neg' in label or 'label_0' in label:
                    top_label = "Negative"
                else:
                    top_label = "Neutral"
                    
        # Check if default binary model didn't fill "Neutral"
        if prob_dict["Neutral"] == 0.0 and "Neutral" not in [pred['label'].lower() for pred in predictions if 'label' in pred]:
            # Binary fallback: calculate how close to neutral it is
            diff = abs(prob_dict["Positive"] - prob_dict["Negative"])
            if diff < 0.15:
                top_label = "Neutral"
                prob_dict["Neutral"] = round(1.0 - diff, 4)
                # re-normalize
                total_s = prob_dict["Positive"] + prob_dict["Negative"] + prob_dict["Neutral"]
                prob_dict["Positive"] = round(prob_dict["Positive"] / total_s, 4)
                prob_dict["Negative"] = round(prob_dict["Negative"] / total_s, 4)
                prob_dict["Neutral"] = round(prob_dict["Neutral"] / total_s, 4)
                top_score = prob_dict["Neutral"]

        return {
            "sentiment": top_label,
            "score": round(top_score, 4),
            "probabilities": prob_dict,
            "source": "huggingface"
        }
    except Exception as e:
        print(f"Exception during transformers inference: {e}. Falling back to lexicon analysis.")
        return fallback_analysis(text)
