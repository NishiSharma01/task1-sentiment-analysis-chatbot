import random

# Empathetic response templates based on sentiment
RESPONSES = {
    "Positive": [
        "That's absolutely wonderful to hear! 😊 Your positive energy is contagious. What else is on your mind?",
        "Awesome! I'm so glad things are going well. 🎉 How can I help you keep this great momentum going?",
        "That sounds fantastic! It's always a pleasure to hear good news. Is there anything else you'd like to share or work on today?",
        "Brilliant! It sounds like you're in a great spot. Let's make the most of this positive vibe. What's next?",
        "I love the positivity! 🌟 Thanks for sharing that with me. How can I assist you further?"
    ],
    "Negative": [
        "I'm really sorry to hear that you're feeling this way or dealing with this. 😔 It sounds tough. Please take it easy on yourself.",
        "I hear you, and it is completely valid to feel this way. I'm here to listen if you want to write more about it, or we can focus on something else to help distract you.",
        "That sounds really challenging. Remember that difficult moments are temporary, but being kind to yourself is important. How can I best support you right now?",
        "I'm sending some virtual support your way. 🫂 If there's any task I can help take off your plate or if you just want to talk, I'm here.",
        "I'm sorry things are feeling heavy right now. 🤍 Take a deep breath. Let me know how I can help make things a little easier for you."
    ],
    "Neutral": [
        "Got it, thanks for sharing. 👍 How can I help you explore this further or assist you with other tasks?",
        "Understood. That sounds like a balanced perspective. What would you like to focus on next?",
        "I see. Let me know if there's anything specific you'd like to look into or if you need any analysis on this.",
        "Alright, makes sense. How can I help you with your goals today?",
        "Understood. Let me know what you'd like to dive into next!"
    ]
}

SPECIFIC_TRIGGERS = {
    "sad": "I'm sorry you're feeling sad. 🥺 Sometimes taking a small break or talking it out helps. I'm here to listen if you want to share.",
    "tired": "Feeling tired is your body's way of asking for rest. ☕ Make sure you take a break if you can! What's draining you the most today?",
    "angry": "I hear that you're frustrated/angry. 😤 It's totally okay to vent. Take a moment, and let me know what caused this situation.",
    "hello": "Hello! I'm your Sentiment Analysis Chatbot. How are you feeling today?",
    "hi": "Hi there! How's your day going? I'm here to chat and analyze the sentiment of whatever is on your mind."
}

def generate_response(user_text: str, sentiment: str, score: float) -> str:
    """
    Generates an empathetic chatbot response based on the user's input,
    the detected sentiment class, and the model's confidence score.
    """
    user_text_clean = user_text.strip().lower()
    
    # Check for specific greetings or simple keywords
    for keyword, custom_resp in SPECIFIC_TRIGGERS.items():
        if keyword == user_text_clean or (len(user_text_clean) > 2 and keyword in user_text_clean.split()):
            return custom_resp
            
    # Base response based on sentiment class
    possible_responses = RESPONSES.get(sentiment, RESPONSES["Neutral"])
    base_response = random.choice(possible_responses)
    
    # Customize based on confidence score
    if sentiment == "Positive" and score > 0.9:
        base_response += " (Wow, you seem super excited! 🚀)"
    elif sentiment == "Negative" and score > 0.9:
        base_response += " (Please remember that you don't have to carry this alone. I'm here. 🌸)"
    elif sentiment == "Neutral" and score > 0.95:
        base_response += " (Very clear and objective! Let's keep moving forward.)"
        
    return base_response
