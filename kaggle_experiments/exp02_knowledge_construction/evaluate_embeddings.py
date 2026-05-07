import os
import pandas as pd
import numpy as np
import torch
import time
import json
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util

# Dynamic path resolution to handle execution from different directories
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../.."))

VAL_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "val_preliminary_500c_100s.csv")
CODEBOOK_PATH = os.path.join(PROJECT_ROOT, "data", "kbli_codebook_final.csv")

# Fallback for kaggle environments if PROJECT_ROOT doesn't match
if not os.path.exists(VAL_DATA_PATH):
    VAL_DATA_PATH = "/kaggle/input/kbli-classification-data/val_preliminary_500c_100s.csv"
    CODEBOOK_PATH = "/kaggle/input/kbli-classification-data/kbli_codebook_final.csv"

# Fallback for local testing if running from project root
if not os.path.exists(VAL_DATA_PATH) and os.path.exists("data/val_preliminary_500c_100s.csv"):
    VAL_DATA_PATH = "data/val_preliminary_500c_100s.csv"
    CODEBOOK_PATH = "data/kbli_codebook_final.csv"

MODELS_TO_EVALUATE = [
    "LazarusNLP/all-indo-e5-small-v4",
    "BAAI/bge-m3",
    "sentence-transformers/all-MiniLM-L12-v2"
]

BATCH_SIZE = 128

def evaluate_model(model_name, queries, query_labels, corpus_texts, corpus_labels, device):
    print(f"\n{'='*50}")
    print(f"Evaluating model: {model_name}")
    print(f"{'='*50}")
    
    try:
        model = SentenceTransformer(model_name, device=device)
    except Exception as e:
        print(f"Error loading {model_name}: {e}")
        return None

    # E5 models usually require prefixes
    is_e5 = "e5" in model_name.lower()
    
    if is_e5:
        q_prefix = "query: "
        c_prefix = "passage: "
        queries_to_encode = [q_prefix + str(q) for q in queries]
        corpus_to_encode = [c_prefix + str(c) for c in corpus_texts]
    else:
        queries_to_encode = [str(q) for q in queries]
        corpus_to_encode = [str(c) for c in corpus_texts]

    start_time = time.time()

    print("Encoding corpus (Knowledge Base)...")
    # Convert corpus to tensor embeddings
    corpus_embeddings = model.encode(corpus_to_encode, batch_size=BATCH_SIZE, show_progress_bar=True, convert_to_tensor=True)
    
    print("Encoding queries (Validation Set)...")
    # Convert queries to tensor embeddings
    query_embeddings = model.encode(queries_to_encode, batch_size=BATCH_SIZE, show_progress_bar=True, convert_to_tensor=True)

    print("Calculating similarities and metrics...")
    
    # Initialize metrics
    top_1 = 0
    top_3 = 0
    top_5 = 0
    top_10 = 0
    mrr = 0.0
    
    num_queries = len(queries)
    
    # Use util.semantic_search to efficiently compute cosine similarities and get top_k
    # This chunks queries internally to save memory
    hits = util.semantic_search(query_embeddings, corpus_embeddings, top_k=10)
    
    for i, hit_list in enumerate(hits):
        true_label = str(query_labels[i]).zfill(5)
        
        found_rank = -1
        # hit_list is sorted by score descending
        for rank, hit in enumerate(hit_list):
            corpus_idx = hit['corpus_id']
            pred_label = str(corpus_labels[corpus_idx]).zfill(5)
            
            if pred_label == true_label:
                found_rank = rank + 1
                break
                
        if found_rank > 0:
            if found_rank == 1:
                top_1 += 1
            if found_rank <= 3:
                top_3 += 1
            if found_rank <= 5:
                top_5 += 1
            if found_rank <= 10:
                top_10 += 1
            mrr += 1.0 / found_rank

    eval_time = time.time() - start_time

    metrics = {
        "Top-1 Accuracy": round(top_1 / num_queries, 4),
        "Top-3 Accuracy": round(top_3 / num_queries, 4),
        "Top-5 Accuracy": round(top_5 / num_queries, 4),
        "Top-10 Accuracy": round(top_10 / num_queries, 4),
        "MRR": round(mrr / num_queries, 4),
        "Eval Time (s)": round(eval_time, 2)
    }
    
    print(f"\nResults for {model_name}:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
        
    # Clear CUDA memory
    del model
    del corpus_embeddings
    del query_embeddings
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
    return metrics

def main():
    print(f"Loading data from:")
    print(f"  - {VAL_DATA_PATH}")
    print(f"  - {CODEBOOK_PATH}")
    
    if not os.path.exists(VAL_DATA_PATH):
        raise FileNotFoundError(f"Validation data not found at {VAL_DATA_PATH}")
    if not os.path.exists(CODEBOOK_PATH):
        raise FileNotFoundError(f"Codebook data not found at {CODEBOOK_PATH}")
        
    val_df = pd.read_csv(VAL_DATA_PATH)
    codebook_df = pd.read_csv(CODEBOOK_PATH)
    
    # Format KBLI level 5 codes to have 5 digits with leading zeros
    val_df['kbli_level5'] = val_df['kbli_level5'].astype(str).str.zfill(5)
    codebook_df['code_lv5'] = codebook_df['code_lv5'].astype(str).str.zfill(5)
    
    # Drop rows with NaN
    val_df = val_df.dropna(subset=['text_joined', 'kbli_level5'])
    codebook_df = codebook_df.dropna(subset=['enriched_text_final', 'code_lv5'])
    
    # Extract lists
    corpus_texts = codebook_df['enriched_text_final'].tolist()
    corpus_labels = codebook_df['code_lv5'].tolist()
    
    queries = val_df['text_joined'].tolist()
    query_labels = val_df['kbli_level5'].tolist()
    
    print(f"Total queries to evaluate: {len(queries)}")
    print(f"Total knowledge base classes: {len(corpus_texts)}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    results = {}
    
    for model_name in MODELS_TO_EVALUATE:
        metrics = evaluate_model(model_name, queries, query_labels, corpus_texts, corpus_labels, device)
        if metrics:
            results[model_name] = metrics
            
    # Save results to a JSON file
    out_dir = os.path.dirname(os.path.abspath(__file__))
    results_path = os.path.join(out_dir, "embedding_evaluation_results.json")
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4)
        
    print(f"\nEvaluation complete. Results saved to: {results_path}")
    
    # Print a summary markdown table to console
    print("\n--- Summary ---")
    df_results = pd.DataFrame(results).T
    print(df_results.to_markdown())

if __name__ == "__main__":
    main()
