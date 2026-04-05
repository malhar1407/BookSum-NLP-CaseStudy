import sys
import os
import json

sys.path.insert(0, os.path.dirname(__file__))

from data.preprocess import load_data, preprocess
from models import (model1_tfidf_textrank, model2_lsa, model3_lexrank,
                    model4_bart, model5_t5)
from evaluation.evaluate import compare_models

NUM_SAMPLES = 50
CACHE_FILE = "evaluation/cache.json"

MODELS = {
    'TF-IDF TextRank': model1_tfidf_textrank,
    'LSA':             model2_lsa,
    'LexRank':         model3_lexrank,
    'BART':            model4_bart,
    'T5':              model5_t5,
}

def load_cache():
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE) as f:
            return json.load(f)
    return {}

def save_cache(cache):
    with open(CACHE_FILE, 'w') as f:
        json.dump(cache, f)

def main():
    print("Loading and preprocessing data...")
    dataset = load_data(split='test', num_samples=NUM_SAMPLES)
    samples = preprocess(dataset)
    references = [summary for _, summary in samples]

    cache = load_cache()
    results = {}

    for i, (name, module) in enumerate(MODELS.items(), 1):
        if name in cache:
            print(f"[{i}/5] {name}: loaded from cache.")
            results[name] = cache[name]
        else:
            print(f"[{i}/5] Running {name}...")
            results[name] = module.run(samples)
            cache[name] = results[name]
            save_cache(cache)

    print("\nEvaluating all models...")
    compare_models(results, references)

if __name__ == '__main__':
    main()
