"""Model 4: BART Abstractive Summarizer (facebook/bart-large-cnn)"""
from transformers import pipeline

def get_summarizer():
    return pipeline("summarization", model="facebook/bart-large-cnn", device=-1)

def bart_summarize(summarizer, text, max_chunk=1024):
    # BART has a 1024 token limit — truncate input
    words = text.split()
    chunk = ' '.join(words[:max_chunk])
    try:
        result = summarizer(chunk, max_length=200, min_length=50, do_sample=False)
        return result[0]['summary_text']
    except Exception:
        return chunk[:500]

def run(samples):
    from tqdm import tqdm
    summarizer = get_summarizer()
    return [bart_summarize(summarizer, article) for article, _ in tqdm(samples, desc="BART")]
