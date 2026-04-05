from datasets import load_dataset
import nltk
import re

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

def load_data(split='test', num_samples=100):
    """Load BookSum dataset from HuggingFace."""
    dataset = load_dataset("kmfoda/booksum", split=split, trust_remote_code=True)
    dataset = dataset.select(range(min(num_samples, len(dataset))))
    return dataset

def clean_text(text):
    """Basic text cleaning."""
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s.,!?;:\'\"-]', '', text)
    return text.strip()

def preprocess(dataset):
    """Return list of (article, summary) tuples after cleaning."""
    samples = []
    for item in dataset:
        chapter = clean_text(item.get('chapter', '') or item.get('article', '') or '')
        summary = clean_text(item.get('summary_text', '') or item.get('summary', '') or '')
        if chapter and summary:
            samples.append((chapter, summary))
    print(f"Loaded {len(samples)} samples.")
    return samples
