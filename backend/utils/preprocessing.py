import re

def normalize_telugu_text(text: str) -> str:
    """
    Preprocesses and normalizes Telugu text.
    - Removes URLs
    - Removes zero-width joiners/non-joiners noise
    - Collapses multiple whitespace
    """
    if not isinstance(text, str):
        return ""
    
    # Remove URLs
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
    
    # Remove zero-width formatting characters commonly found in scraped Indic text
    text = text.replace('\u200c', '').replace('\u200d', '')
    
    # Normalize multiple whitespaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def preprocess_batch(texts: list) -> list:
    """Applies normalization to an entire batch of texts."""
    return [normalize_telugu_text(t) for t in texts]
