"""Model 1: TF-IDF + TextRank Extractive Summarizer"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import nltk

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

def tfidf_textrank_summarize(text, num_sentences=5):
    sentences = nltk.sent_tokenize(text)
    if len(sentences) <= num_sentences:
        return text

    vectorizer = TfidfVectorizer(stop_words='english')
    try:
        tfidf_matrix = vectorizer.fit_transform(sentences)
    except ValueError:
        return text

    sim_matrix = cosine_similarity(tfidf_matrix)
    scores = sim_matrix.sum(axis=1)
    top_indices = sorted(np.argsort(scores)[-num_sentences:])
    return ' '.join([sentences[i] for i in top_indices])

def run(samples):
    from tqdm import tqdm
    return [tfidf_textrank_summarize(article) for article, _ in tqdm(samples, desc="TF-IDF TextRank")]
