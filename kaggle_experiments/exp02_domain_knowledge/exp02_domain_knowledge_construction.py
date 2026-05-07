import os
import json
import torch
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import torch.nn.functional as F

def construct_domain_knowledge(codebook_path, output_dir, model_name="BAAI/bge-m3", train_path=None):
    print(f"=== EXP-02: Domain Knowledge Construction ===")
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Load Codebook
    print(f"Loading KBLI Codebook from: {codebook_path}")
    df_codebook = pd.read_csv(codebook_path, dtype={'code_lv5': str})
    df_codebook['code_lv5'] = df_codebook['code_lv5'].str.zfill(5)
    
    # Check if enriched_text_final is present
    if 'enriched_text_final' not in df_codebook.columns:
        raise ValueError("Column 'enriched_text_final' not found in codebook. Please run the enrichment step first.")
        
    # Sort by code_lv5 to ensure consistent ordering
    df_codebook = df_codebook.sort_values('code_lv5').reset_index(drop=True)
    
    # Export enriched JSON
    kbli_enriched = df_codebook.to_dict(orient='records')
    enriched_path = os.path.join(output_dir, "kbli_enriched.json")
    with open(enriched_path, 'w', encoding='utf-8') as f:
        json.dump(kbli_enriched, f, ensure_ascii=False, indent=2)
    print(f"[1/4] Saved kbli_enriched.json with {len(kbli_enriched)} classes.")
    
    # 2. Extract Prototype Labels
    labels = df_codebook['code_lv5'].tolist()
    labels_dict = {i: code for i, code in enumerate(labels)}
    
    labels_path = os.path.join(output_dir, "prototype_labels.json")
    with open(labels_path, 'w', encoding='utf-8') as f:
        json.dump(labels_dict, f, ensure_ascii=False, indent=2)
    print(f"[2/4] Saved prototype_labels.json.")
    
    # 3. Construct Prototype Vectors
    print(f"[3/4] Loading embedding model: {model_name} (This may take a while...)")
    # Setting device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)
    
    texts_to_encode = df_codebook['enriched_text_final'].tolist()
    
    print(f"Encoding {len(texts_to_encode)} classes to create prototypes...")
    # Encode with show_progress_bar
    prototypes = model.encode(texts_to_encode, batch_size=64, show_progress_bar=True, convert_to_tensor=True)
    
    # L2 Normalization
    prototypes = F.normalize(prototypes, p=2, dim=1)
    
    # Convert to numpy and save
    prototypes_np = prototypes.cpu().numpy()
    matrix_path = os.path.join(output_dir, "prototype_vectors.npy")
    np.save(matrix_path, prototypes_np)
    print(f"Saved prototype_matrix.npy with shape: {prototypes_np.shape}")
    
    # 4. Soft Label Temperature Selection (Tau)
    print(f"[4/4] Estimating optimal soft label temperature (tau)...")
    best_tau = 0.1
    # If training data is available, perform grid search as specified in PRD
    if train_path and os.path.exists(train_path):
        print(f"Loading training data from {train_path} for grid search...")
        df_train = pd.read_csv(train_path)
        # Sample subset to speed up grid search
        sample_size = min(5000, len(df_train))
        df_sample = df_train.sample(n=sample_size, random_state=42)
        sample_texts = df_sample['text_joined'].tolist()
        
        print(f"Encoding {sample_size} training samples for grid search...")
        sample_embs = model.encode(sample_texts, batch_size=64, show_progress_bar=True, convert_to_tensor=True)
        sample_embs = F.normalize(sample_embs, p=2, dim=1)
        
        # Grid Search
        tau_grid = [0.05, 0.1, 0.3, 0.5, 1.0]
        # Target entropy is 2-5 bits. For ~500 classes, max entropy is log2(500) ≈ 8.9 bits.
        best_diff = float('inf')
        target_entropy = 3.5 # midpoint of 2-5
        
        print("Grid search results:")
        for tau in tau_grid:
            # Cosine similarity
            sim = torch.matmul(sample_embs, prototypes.T) # (B, C)
            soft_labels = F.softmax(sim / tau, dim=1)
            
            # Compute average entropy
            entropy = -torch.sum(soft_labels * torch.log2(soft_labels + 1e-9), dim=1)
            mean_entropy = entropy.mean().item()
            print(f"  tau = {tau:.2f} -> mean entropy = {mean_entropy:.2f} bits")
            
            diff = abs(mean_entropy - target_entropy)
            if diff < best_diff and mean_entropy > 1.0: # Ensure it doesn't just collapse to 0
                best_diff = diff
                best_tau = tau
        print(f"Selected best tau: {best_tau}")
    else:
        print("Training data not provided/found. Using default tau = 0.1")
        
    tau_path = os.path.join(output_dir, "soft_label_temperature.json")
    with open(tau_path, 'w', encoding='utf-8') as f:
        json.dump({"temperature_tau": best_tau}, f, indent=2)
    print(f"Saved soft_label_temperature.json")
    
    print("\nEXP-02 Construction Completed Successfully!")

if __name__ == "__main__":
    base_dir = r"d:\PROJECT\pilot_project"
    codebook_path = os.path.join(base_dir, "data", "kbli_codebook_final.csv")
    train_path = os.path.join(base_dir, "data", "train_preliminary_500c_100s.csv")
    
    # Using domain_knowledge directory as the output dir for this local execution
    # On Kaggle this would be /kaggle/working/
    output_dir = os.path.join(base_dir, "data", "domain_knowledge")
    
    construct_domain_knowledge(
        codebook_path=codebook_path, 
        output_dir=output_dir,
        model_name="BAAI/bge-m3",
        train_path=train_path
    )
