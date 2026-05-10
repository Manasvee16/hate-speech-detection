import re
import pandas as pd
from typing import Optional


def clean_text(text: str, keep_emojis: bool = False) -> str:
    """
    Clean and preprocess text for hate speech detection.
    
    Handles code-mixed Hinglish text by:
    - Removing URLs
    - Removing mentions (@user)
    - Removing hashtags (keeping the text content)
    - Removing special characters (optionally preserving emojis)
    - Converting to lowercase
    - Handling extra whitespace
    
    Args:
        text (str): Input text to clean
        keep_emojis (bool): If True, preserve emojis as features. Default: False
    
    Returns:
        str: Cleaned text
        
    Example:
        >>> clean_text("Check this @user http://example.com #Hate", keep_emojis=False)
        'check this hate'
    """
    if not isinstance(text, str):
        return ""
    
    # Remove URLs (http, https, www)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove mentions (@user)
    text = re.sub(r'@\w+', '', text)
    
    # Remove hashtags but keep the word after # (e.g., #hate becomes hate)
    text = re.sub(r'#(\w+)', r'\1', text)
    
    # Remove emojis
    # Covers various Unicode ranges for emojis
    emoji_pattern = (
        r'[\U0001F1E0-\U0001F1FF]|'  # Flags (iOS)
        r'[\U0001F300-\U0001F5FF]|'  # Symbols & pictographs
        r'[\U0001F600-\U0001F64F]|'  # Emoticons
        r'[\U0001F680-\U0001F6FF]|'  # Transport & map symbols
        r'[\U0001F700-\U0001F77F]|'  # Alchemical symbols
        r'[\U0001F780-\U0001F7FF]|'  # Geometric shapes extended
        r'[\U0001F800-\U0001F8FF]|'  # Supplemental arrows-C
        r'[\u2600-\u26FF]|'          # Miscellaneous symbols
        r'[\u2700-\u27BF]'           # Dingbats
    )
    
    if not keep_emojis:
        text = re.sub(emoji_pattern, '', text)
    
    # Remove special characters but preserve:
    # - Alphanumeric characters (a-z, A-Z, 0-9)
    # - Devanagari script (Hindi) - Unicode range U+0900 to U+097F
    # - Spaces
    # Note: This preserves emojis if keep_emojis=True
    if keep_emojis:
        text = re.sub(r'[^a-zA-Z0-9\s\u0900-\u097F' + emoji_pattern + ']', '', text)
    else:
        text = re.sub(r'[^a-zA-Z0-9\s\u0900-\u097F]', '', text)
    
    # Convert to lowercase
    text = text.lower()
    
    # Handle extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def preprocess_dataframe(df: pd.DataFrame, text_column: str, keep_emojis: bool = False) -> pd.DataFrame:
    """
    Apply text cleaning to a dataframe column.
    
    Adds a new column with cleaned text without modifying the original dataframe.
    
    Args:
        df (pd.DataFrame): Input dataframe
        text_column (str): Name of the column containing text to clean
        keep_emojis (bool): If True, preserve emojis as features. Default: False
    
    Returns:
        pd.DataFrame: Dataframe with additional cleaned text column named '{text_column}_cleaned'
        
    Raises:
        ValueError: If text_column not found in dataframe
        
    Example:
        >>> df = pd.DataFrame({'text': ['@user Check http://example.com #Hate']})
        >>> df_cleaned = preprocess_dataframe(df, 'text')
        >>> df_cleaned['text_cleaned'].values
        array(['check hate'], dtype=object)
    """
    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' not found in dataframe")
    
    # Create a copy to avoid modifying original dataframe
    df_copy = df.copy()
    df_copy[f'{text_column}_cleaned'] = df_copy[text_column].apply(
        lambda x: clean_text(str(x), keep_emojis=keep_emojis)
    )
    
    return df_copy


if __name__ == "__main__":
    # Test examples
    test_texts = [
        "Check this link http://example.com #HateSpeech @user123 What a great day!",
        "यह देशद्रोही है!!! 😡😡 @twitter #Boycott",
        "love this movie!!!   https://bit.ly/movie    Amazing!!!",
        "@user1 @user2 This is really bad #FakeNews",
        "हिंदी में लिखा है और अंग्रेजी भी है! 🔥💯",
    ]
    
    print("=" * 80)
    print("TEXT CLEANING EXAMPLES - HATE SPEECH DETECTION (HINGLISH)")
    print("=" * 80)
    
    for i, text in enumerate(test_texts, 1):
        cleaned_without_emoji = clean_text(text, keep_emojis=False)
        cleaned_with_emoji = clean_text(text, keep_emojis=True)
        
        print(f"\nExample {i}:")
        print(f"Original:              {text}")
        print(f"Cleaned (no emoji):    {cleaned_without_emoji}")
        print(f"Cleaned (with emoji):  {cleaned_with_emoji}")
    
    print("\n" + "=" * 80)
    print("DATAFRAME PREPROCESSING EXAMPLE")
    print("=" * 80)
    
    # Create sample dataframe
    sample_data = {
        'text': [
            "Check this @user123 http://example.com #HateSpeech 😡",
            "😡 This is terrible!!! #Boycott @admin",
            "I love India 🇮🇳💚 #ProudIndian",
        ],
        'label': ['hate', 'hate', 'positive']
    }
    
    df = pd.DataFrame(sample_data)
    print("\nOriginal DataFrame:")
    print(df)
    
    df_cleaned = preprocess_dataframe(df, 'text', keep_emojis=False)
    print("\n\nCleaned DataFrame (without emojis):")
    print(df_cleaned)
    
    df_cleaned_emoji = preprocess_dataframe(df, 'text', keep_emojis=True)
    print("\n\nCleaned DataFrame (with emojis preserved):")
    print(df_cleaned_emoji)
