from rouge_score import rouge_scorer
import nltk
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('wordnet', quiet=True)

def compute_rouge(predictions, references):
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    r1, r2, rl = [], [], []
    for pred, ref in zip(predictions, references):
        s = scorer.score(ref, pred)
        r1.append(s['rouge1'].fmeasure)
        r2.append(s['rouge2'].fmeasure)
        rl.append(s['rougeL'].fmeasure)
    return {
        'ROUGE-1': round(sum(r1) / len(r1), 4),
        'ROUGE-2': round(sum(r2) / len(r2), 4),
        'ROUGE-L': round(sum(rl) / len(rl), 4),
    }

def compute_meteor(predictions, references):
    from nltk.translate.meteor_score import meteor_score
    scores = []
    for pred, ref in zip(predictions, references):
        ref_tokens = nltk.word_tokenize(ref.lower())
        pred_tokens = nltk.word_tokenize(pred.lower())
        scores.append(meteor_score([ref_tokens], pred_tokens))
    return {'METEOR': round(sum(scores) / len(scores), 4)}

def compute_bertscore(predictions, references):
    from bert_score import score as bscore
    P, R, F1 = bscore(predictions, references, lang='en', verbose=False)
    return {'BERTScore-F1': round(F1.mean().item(), 4)}

def compare_models(results: dict, references: list):
    rows = []
    for model_name, preds in tqdm(results.items(), desc="Evaluating models"):
        scores = {}
        scores.update(compute_rouge(preds, references))
        scores.update(compute_meteor(preds, references))
        scores.update(compute_bertscore(preds, references))
        scores['Model'] = model_name
        rows.append(scores)

    df = pd.DataFrame(rows).set_index('Model')
    print("\n=== Evaluation Results ===")
    print(df.to_string())
    df.to_csv("evaluation/results.csv")

    df.plot(kind='bar', figsize=(12, 6), colormap='viridis')
    plt.title('Model Comparison')
    plt.ylabel('Score')
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.savefig("evaluation/comparison.png", dpi=150)
    plt.show()
    print("\nSaved: evaluation/results.csv, evaluation/comparison.png")
    return df
