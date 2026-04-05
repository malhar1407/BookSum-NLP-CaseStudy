"""Model 5: T5 Abstractive Summarizer (t5-small)"""
from transformers import pipeline

def get_summarizer():
    return pipeline("summarization", model="t5-small", tokenizer="t5-small", device=-1)

def t5_summarize(summarizer, text, max_chunk=512):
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
    return [t5_summarize(summarizer, article) for article, _ in tqdm(samples, desc="T5")]
