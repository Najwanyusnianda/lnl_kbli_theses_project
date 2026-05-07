import os
import pandas as pd
import numpy as np
import torch
import time
import json
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util
from rank_bm25 import BM25Okapi

# --- Konfigurasi Path & Model ---
MODEL_NAME = "LazarusNLP/all-indo-e5-small-v4"
VAL_DATA_PATH = "data/val_preliminary_500c_100s.csv" # Sesuaikan path Anda
CODEBOOK_PATH = "data/kbli_codebook_final.csv"
BATCH_SIZE = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- 1. Fungsi Peningkatan (Enhancement Functions) ---

def build_rich_corpus(codebook_df):
    """Tahap 1: Memperkaya Corpus (Multi-entry per Label)"""
    corpus_texts = []
    corpus_labels = []
    
    for _, row in codebook_df.iterrows():
        kbli_code = str(row['code_lv5']).zfill(5)
        
        # Entry 1: Judul/Nama KBLI
        corpus_texts.append(f"passage: {row['title_lv5']}")
        corpus_labels.append(kbli_code)
        
        # Entry 2: Judul + Deskripsi (jika ada)
        if 'description' in row and pd.notna(row['description']):
            corpus_texts.append(f"passage: {row['title_lv5']}. {row['description']}")
            corpus_labels.append(kbli_code)
            
        # Entry 3: Konteks Hierarki
        if 'title_lv1' in row and 'title_lv3' in row:
            hier = f"{row['title_lv1']} > {row['title_lv3']} > {row['title_lv5']}"
            corpus_texts.append(f"passage: {hier}")
            corpus_labels.append(kbli_code)
            
    return corpus_texts, corpus_labels

def expand_query(text):
    """Tahap 2: Query Expansion (Rule-based)"""
    # Menambahkan konteks untuk membantu model embedding memahami domain
    return f"query: usaha atau kegiatan: {text}. jenis usaha perdagangan atau jasa atau industri."

# --- 2. Kelas Hybrid Search ---

class HybridRetriever:
    """Tahap 3: Gabungan BM25 + Semantic Search"""
    def __init__(self, corpus_texts, corpus_labels, model, alpha=0.5):
        self.corpus_labels = corpus_labels
        self.alpha = alpha 
        self.model = model
        
        # BM25 Indexing (Lexical)
        # Hapus prefix "passage: " untuk BM25 agar pencarian kata kunci murni
        clean_corpus = [t.replace("passage: ", "").lower().split() for t in corpus_texts]
        self.bm25 = BM25Okapi(clean_corpus)
        
        # Semantic Indexing
        self.corpus_emb = model.encode(corpus_texts, convert_to_tensor=True, show_progress_bar=True)

    def search(self, query_text, top_k=10):
        # 1. BM25 Score
        tokenized_query = query_text.replace("query: ", "").lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        # Normalisasi Min-Max
        if (bm25_scores.max() - bm25_scores.min()) > 0:
            bm25_norm = (bm25_scores - bm25_scores.min()) / (bm25_scores.max() - bm25_scores.min())
        else:
            bm25_norm = bm25_scores

        # 2. Semantic Score
        q_emb = self.model.encode(query_text, convert_to_tensor=True, show_progress_bar=False)
        sem_sim = util.cos_sim(q_emb, self.corpus_emb)[0].cpu().numpy()
        
        # 3. Fusion
        fused_scores = (self.alpha * sem_sim) + ((1 - self.alpha) * bm25_norm)
        top_idx = np.argsort(fused_scores)[::-1][:top_k]
        
        return [(self.corpus_labels[i], fused_scores[i]) for i in top_idx]

# --- 3. Core Evaluation Engine ---

def run_evaluation(method_name, queries, true_labels, corpus_texts, corpus_labels, model, hybrid_obj=None, expansion=False):
    print(f"\nEvaluating: {method_name}")
    top_1, mrr = 0, 0.0
    num_queries = len(queries)
    
    # Pre-encode corpus for non-hybrid methods to save time
    if method_name != "Tahap 3: Hybrid BM25+Semantic":
        corpus_emb = model.encode(corpus_texts, convert_to_tensor=True, show_progress_bar=False)

    for i in tqdm(range(num_queries)):
        query = queries[i]
        true_label = str(true_labels[i]).zfill(5)
        
        if expansion:
            query = expand_query(query)
        else:
            query = f"query: {query}"

        # Get top-10 hits
        if hybrid_obj:
            hits = hybrid_obj.search(query, top_k=10)
            # format: [(label, score), ...]
            pred_labels = [h[0] for h in hits]
        else:
            q_emb = model.encode(query, convert_to_tensor=True, show_progress_bar=False)
            hit_results = util.semantic_search(q_emb, corpus_emb, top_k=10)[0]
            pred_labels = [corpus_labels[h['corpus_id']] for h in hit_results]

        # Calculate metrics
        if true_label in pred_labels:
            rank = pred_labels.index(true_label) + 1
            if rank == 1: top_1 += 1
            mrr += 1.0 / rank

    return {"Top-1": round(top_1/num_queries, 4), "MRR": round(mrr/num_queries, 4)}

# --- 4. Main Execution ---

def main():
    # Load Data
    val_df = pd.read_csv(VAL_DATA_PATH).dropna(subset=['text_joined', 'kbli_level5'])
    codebook_df = pd.read_csv(CODEBOOK_PATH).dropna(subset=['title_lv5', 'code_lv5'])
    
    model = SentenceTransformer(MODEL_NAME, device=DEVICE)
    results = {}

    # --- Eksperimen 0: Zero-shot (Baseline) ---
    c_texts_0 = [f"passage: {t}" for t in codebook_df['title_lv5'].tolist()]
    c_labels_0 = [str(c).zfill(5) for c in codebook_df['code_lv5'].tolist()]
    results["Baseline (Zero-shot)"] = run_evaluation(
        "Baseline", val_df['text_joined'].tolist(), val_df['kbli_level5'].tolist(), 
        c_texts_0, c_labels_0, model
    )

    # --- Eksperimen 1: Corpus Enrichment ---
    c_texts_1, c_labels_1 = build_rich_corpus(codebook_df)
    results["Tahap 1: Corpus Enrichment"] = run_evaluation(
        "Tahap 1", val_df['text_joined'].tolist(), val_df['kbli_level5'].tolist(), 
        c_texts_1, c_labels_1, model
    )

    # --- Eksperimen 2: Query Expansion ---
    # Menggunakan corpus dari Tahap 1 + Query Expansion
    results["Tahap 2: Query Expansion"] = run_evaluation(
        "Tahap 2", val_df['text_joined'].tolist(), val_df['kbli_level5'].tolist(), 
        c_texts_1, c_labels_1, model, expansion=True
    )

    # --- Eksperimen 3: Hybrid Search ---
    hybrid_engine = HybridRetriever(c_texts_1, c_labels_1, model, alpha=0.6)
    results["Tahap 3: Hybrid BM25+Semantic"] = run_evaluation(
        "Tahap 3", val_df['text_joined'].tolist(), val_df['kbli_level5'].tolist(), 
        c_texts_1, c_labels_1, model, hybrid_obj=hybrid_engine, expansion=True
    )

    # Summary
    print("\n" + "="*30)
    print("FINAL COMPARISON TABLE")
    print("="*30)
    print(pd.DataFrame(results).T.to_markdown())

if __name__ == "__main__":
    main()