from sklearn.feature_extraction.text import TfidfVectorizer

def compute_tfidf(splits, char_level=False):
    """
    Computes TF-IDF features for training and testing datasets.

    Parameters:
        splits (list): A list of three elements where:
                        - splits[0] is the training data,
                        - splits[1] is the validation data (unused here),
                        - splits[2] is the test data.
                        Each element should be a list of sentences, and each sentence is a list of tokens.
        char_level (bool): If True, use character-level tokenization; otherwise, use word-level tokenization.

    Returns:
        train_tfidf, test_tfidf: The TF-IDF transformed training and test data.
    """
    if char_level:
        # If char_level is True, we configure the vectorizer to break text into characters.
        # analyzer='char' means that individual characters (or character n-grams) are the tokens.
        # ngram_range=(1, 1) specifies that we only consider individual characters.
        # max_features limits the vocabulary size to 5000 to avoid memory issues.
        vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(1, 1), max_features=5000)
        # For character-level analysis, join each sentence's characters without spaces.
        # This produces a continuous string where each character is kept in order.
        train_texts = ["".join(sent) for sent in splits[0]]
        test_texts = ["".join(sent) for sent in splits[2]]
    else:
        # Default behavior uses word-level tokenization.
        # The vectorizer will automatically tokenize the text into words.
        vectorizer = TfidfVectorizer(max_features=5000)
        # For word-level analysis, join tokens with a space to form a proper sentence.
        train_texts = [" ".join(sent) for sent in splits[0]]
        test_texts = [" ".join(sent) for sent in splits[2]]

    # Fit the vectorizer on the training data to learn the vocabulary and IDF values,
    # then transform the training texts into TF-IDF feature matrices.
    train_tfidf = vectorizer.fit_transform(train_texts)
    # Use the learned vocabulary to transform the test texts into TF-IDF feature matrices.
    test_tfidf = vectorizer.transform(test_texts)

    return train_tfidf, test_tfidf