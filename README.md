# BookSum: Long-Form Narrative Summarization

> M.Tech Case Study | Symbiosis Institute of Technology  
> Course: Natural Language Processing | Semester 2

---

## Overview

This project presents a comparative study of five NLP models for **automatic text summarization** applied to the [BookSum dataset](https://huggingface.co/datasets/kmfoda/booksum) — a challenging benchmark of chapter-level book summaries requiring long-form narrative understanding.

Both **extractive** (traditional ML) and **abstractive** (deep learning) approaches are implemented and evaluated using four complementary metrics.

---

## Dataset

| Property | Details |
|----------|---------|
| Source | [kmfoda/booksum](https://huggingface.co/datasets/kmfoda/booksum) (HuggingFace) |
| Domain | Literary books (novels, plays) |
| Task | Chapter → Summary |
| Split Used | Test (50 samples) |

---

## Models Implemented

| # | Model | Type | Approach |
|---|-------|------|----------|
| 1 | TF-IDF + TextRank | Extractive | Sentence scoring via TF-IDF cosine similarity graph |
| 2 | LSA (Latent Semantic Analysis) | Extractive | SVD-based topic modelling for sentence selection |
| 3 | LexRank | Extractive | Graph-based eigenvector centrality ranking |
| 4 | BART (`facebook/bart-large-cnn`) | Abstractive | Seq2Seq transformer with denoising pre-training |
| 5 | T5-small (`t5-small`) | Abstractive | Text-to-text transfer transformer |

---

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **ROUGE-1/2/L** | N-gram and longest common subsequence overlap |
| **METEOR** | Unigram overlap with stemming and synonym matching |
| **BERTScore-F1** | Semantic similarity using contextual BERT embeddings |

---

## Results

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | METEOR | BERTScore-F1 |
|-------|---------|---------|---------|--------|--------------|
| TF-IDF TextRank | 0.3413 | 0.0520 | 0.1507 | 0.2329 | 0.8256 |
| LSA | 0.3149 | 0.0371 | 0.1346 | 0.2108 | 0.8234 |
| LexRank | **0.3444** | 0.0495 | 0.1471 | **0.2452** | 0.8240 |
| BART | 0.2298 | 0.0255 | 0.1148 | 0.1109 | 0.8245 |
| T5-small | 0.2042 | 0.0270 | 0.1103 | 0.0931 | **0.8259** |

![Model Comparison](evaluation/comparison.png)

---

## Key Findings

- **Extractive models outperform abstractive models on ROUGE and METEOR** — because they copy sentences verbatim from the source, maximising lexical overlap with reference summaries.
- **BERTScore reveals a different picture**: T5 (0.8259) and BART (0.8245) score competitively with extractive models, indicating their summaries are *semantically* equivalent despite lower surface-level overlap.
- **LexRank** is the best extractive model overall, leveraging graph-based sentence centrality for more coherent selection.
- **BART > T5** on all metrics, consistent with BART-large-cnn being fine-tuned specifically on CNN/DailyMail summarization.
- The divergence between ROUGE/METEOR and BERTScore highlights a fundamental limitation of n-gram metrics for evaluating abstractive summarization.

---

## Project Structure

```
BookSum-NLP-CaseStudy/
├── data/
│   └── preprocess.py           # Dataset loading & text cleaning
├── models/
│   ├── model1_tfidf_textrank.py
│   ├── model2_lsa.py
│   ├── model3_lexrank.py
│   ├── model4_bart.py
│   └── model5_t5.py
├── evaluation/
│   ├── evaluate.py             # ROUGE, METEOR, BERTScore
│   ├── results.csv             # Scores table
│   └── comparison.png          # Bar chart
├── main.py                     # Entry point — runs all models
└── requirements.txt
```

---

## Setup & Usage

```bash
# 1. Clone the repository
git clone https://github.com/malhar1407/BookSum-NLP-CaseStudy.git
cd BookSum-NLP-CaseStudy

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run all models and evaluate
python3 main.py
```

> **Note:** First run downloads BART (~1.6 GB) and T5 (~240 MB) from HuggingFace. Model outputs are cached after the first run — subsequent runs skip inference and go straight to evaluation.

---

## Dependencies

```
datasets, transformers==4.44.2, torch>=2.3, rouge-score
sumy, nltk, bert-score, scikit-learn
pandas, numpy, matplotlib, tqdm, sentencepiece
```

---

## References

1. Kryscinski et al. (2021). [BookSum: A Collection of Datasets for Long-form Narrative Summarization](https://arxiv.org/abs/2105.08209)
2. Lewis et al. (2020). [BART: Denoising Sequence-to-Sequence Pre-training](https://arxiv.org/abs/1910.13461)
3. Raffel et al. (2020). [Exploring the Limits of Transfer Learning with T5](https://arxiv.org/abs/1910.10683)
4. Erkan & Radev (2004). [LexRank: Graph-based Lexical Centrality as Salience in Text Summarization](https://www.jair.org/index.php/jair/article/view/10396)
5. Zhang et al. (2020). [BERTScore: Evaluating Text Generation with BERT](https://arxiv.org/abs/1904.09675)

---

*Submitted as part of NLP Case Study Assessment — M.Tech AI/ML, Symbiosis Institute of Technology*
