"""Model 2: LSA (Latent Semantic Analysis) Extractive Summarizer"""
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer

def lsa_summarize(text, num_sentences=5):
    try:
        parser = PlaintextParser.from_string(text, Tokenizer("english"))
        summarizer = LsaSummarizer()
        summary = summarizer(parser.document, num_sentences)
        return ' '.join(str(s) for s in summary) or text
    except Exception:
        return text

def run(samples):
    from tqdm import tqdm
    return [lsa_summarize(article) for article, _ in tqdm(samples, desc="LSA")]
