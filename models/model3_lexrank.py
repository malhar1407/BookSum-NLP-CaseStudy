"""Model 3: LexRank Graph-based Extractive Summarizer"""
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lex_rank import LexRankSummarizer

def lexrank_summarize(text, num_sentences=5):
    try:
        parser = PlaintextParser.from_string(text, Tokenizer("english"))
        summarizer = LexRankSummarizer()
        summary = summarizer(parser.document, num_sentences)
        return ' '.join(str(s) for s in summary) or text
    except Exception:
        return text

def run(samples):
    from tqdm import tqdm
    return [lexrank_summarize(article) for article, _ in tqdm(samples, desc="LexRank")]
