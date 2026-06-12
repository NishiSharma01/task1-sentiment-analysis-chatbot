import pytest
from utils.sentiment_analyzer import analyze_sentiment, fallback_analysis
from utils.response_generator import generate_response

def test_fallback_analysis_positive():
    """Test fallback sentiment analysis for positive words."""
    result = fallback_analysis("This is a great and awesome day!")
    assert result["sentiment"] == "Positive"
    assert result["score"] == 1.0
    assert result["probabilities"]["Positive"] == 1.0

def test_fallback_analysis_negative():
    """Test fallback sentiment analysis for negative words."""
    result = fallback_analysis("I feel sad and terrible.")
    assert result["sentiment"] == "Negative"
    assert result["score"] == 1.0
    assert result["probabilities"]["Negative"] == 1.0

def test_fallback_analysis_neutral():
    """Test fallback sentiment analysis when no keywords match."""
    result = fallback_analysis("The book is on the table.")
    assert result["sentiment"] == "Neutral"
    assert result["probabilities"]["Neutral"] > 0.3

def test_analyze_sentiment_empty():
    """Test empty input analysis."""
    result = analyze_sentiment("")
    assert result["sentiment"] == "Neutral"
    assert result["score"] == 1.0

def test_generate_response_positive():
    """Test response generation for positive sentiment."""
    response = generate_response("I love this!", "Positive", 0.95)
    # Check if the response contains elements of positive response templates or suffix
    assert "excited" in response or any(p in response for p in ["wonderful", "glad", "momentum", "fantastic", "positivity", "glowing"])

def test_generate_response_negative():
    """Test response generation for negative sentiment."""
    response = generate_response("I am sad.", "Negative", 0.95)
    # Check if the response contains elements of negative response templates or suffix
    assert "alone" in response or any(p in response for p in ["sorry", "valid", "challenging", "support", "heavy", "breath"])

def test_generate_response_neutral():
    """Test response generation for neutral sentiment."""
    response = generate_response("The table is red.", "Neutral", 0.8)
    assert any(p in response for p in ["explore", "focus", "specific", "goals", "dive", "balanced", "makes sense"])

def test_generate_response_specific_trigger():
    """Test response generation for specific user keywords."""
    response = generate_response("hello", "Neutral", 1.0)
    assert "Chatbot" in response
    
    response2 = generate_response("tired", "Negative", 0.9)
    assert "break" in response2
