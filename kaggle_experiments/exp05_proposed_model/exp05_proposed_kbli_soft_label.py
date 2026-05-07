import os
import json
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sentence_transformers import SentenceTransformer

# --- KONFIGURASI SESUAI PRD ---
CONFIG = {
    "model_name": "indobenchmark/indobert-base-p1",
    "embedding_model": "BAAI/bge-m3",
    "lr_backbone": 2e-5,
    "lr_head": 1e-2,
    "batch_size": 32,
    "max_seq_len": 128,
    "epochs": 10,
    "weight_decay": 1e-2,
    "dropout": 0.1,
    "alpha": 0.3,                 # Bobot CE loss vs KL loss
    "temperature_tau": 0.1,       # Akan diambil dari EXP-02 jika ada
    "epoch_warmup": 2,
    "noise_rate": 0.2,            # Fallback (sebaiknya diambil dari EXP-01 noise profile)
    "seed_A": 42,
    "seed_B": 123
}

# --- DATASET & MODEL ---
class KBLIDataset(Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.texts = self.df['text_joined'].tolist()
        self.labels = self.df['label_idx'].tolist()
        self.raw_ids = self.df['row_id'].tolist() if 'row_id' in self.df.columns else range(len(self.df))

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long),
            'text': text,
            'idx': idx,
            'row_id': self.raw_ids[idx]
        }

class IndoBERTClassifier(nn.Module):
    def __init__(self, model_name, num_classes, dropout):
        super(IndoBERTClassifier, self).__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = self.dropout(outputs.pooler_output)
        return self.classifier(pooled_output)

# --- FUNGSI ROBUST CO-TEACHING + LDL ---
def build_soft_label(sample_embeddings, prototypes, tau):
    sample_embeddings = F.normalize(sample_embeddings, p=2, dim=1)
    prototypes = F.normalize(prototypes, p=2, dim=1)
    sim = torch.matmul(sample_embeddings, prototypes.T)
    return F.softmax(sim / tau, dim=1)

def get_loss(model, dataloader, device):
    model.eval()
    losses, indices = np.zeros(len(dataloader.dataset)), np.zeros(len(dataloader.dataset), dtype=int)
    ptr = 0
    with torch.no_grad():
        for batch in dataloader:
            b_input_ids, b_attention_mask, b_labels = batch['input_ids'].to(device), batch['attention_mask'].to(device), batch['labels'].to(device)
            b_idx = batch['idx'].numpy()
            logits = model(b_input_ids, b_attention_mask)
            loss = F.cross_entropy(logits, b_labels, reduction='none')
            batch_size = len(b_labels)
            losses[ptr:ptr+batch_size], indices[ptr:ptr+batch_size] = loss.cpu().numpy(), b_idx
            ptr += batch_size
    return losses, indices

def train_epoch(model_A, model_B, opt_A, opt_B, dataloader, device, current_epoch, noise_rate, epoch_warmup, embedding_model, prototypes, tau, alpha):
    model_A.train()
    model_B.train()
    total_loss_A, total_loss_B = 0, 0
    
    if current_epoch <= epoch_warmup:
        # Tahap 1: Warmup (Independen)
        for batch in dataloader:
            b_input_ids, b_attention_mask, b_labels = batch['input_ids'].to(device), batch['attention_mask'].to(device), batch['labels'].to(device)
            
            opt_A.zero_grad()
            loss_A = F.cross_entropy(model_A(b_input_ids, b_attention_mask), b_labels)
            loss_A.backward()
            opt_A.step()
            total_loss_A += loss_A.item()
            
            opt_B.zero_grad()
            loss_B = F.cross_entropy(model_B(b_input_ids, b_attention_mask), b_labels)
            loss_B.backward()
            opt_B.step()
            total_loss_B += loss_B.item()
    else:
        # Tahap 2: Co-Teaching + KBLI Domain Knowledge
        losses_A, indices_A = get_loss(model_A, dataloader, device)
        losses_B, indices_B = get_loss(model_B, dataloader, device)
        
        keep_num = int(len(losses_A) * (1 - noise_rate))
        clean_idx_A = set(indices_A[np.argsort(losses_A)][:keep_num])
        clean_idx_B = set(indices_B[np.argsort(losses_B)][:keep_num])
        
        for batch in dataloader:
            b_input_ids, b_attention_mask, b_labels = batch['input_ids'].to(device), batch['attention_mask'].to(device), batch['labels'].to(device)
            b_idx, b_text = batch['idx'].numpy(), batch['text']
            
            mask_A = torch.tensor([idx in clean_idx_A for idx in b_idx], dtype=torch.bool).to(device)
            mask_B = torch.tensor([idx in clean_idx_B for idx in b_idx], dtype=torch.bool).to(device)
            
            with torch.no_grad():
                batch_embs = torch.tensor(embedding_model.encode(b_text), dtype=torch.float32).to(device)
                y_soft = build_soft_label(batch_embs, prototypes, tau)
            
            # --- Update Model A menggunakan subset B ---
            opt_A.zero_grad()
            logits_A = model_A(b_input_ids, b_attention_mask)
            loss_clean_A = F.cross_entropy(logits_A[mask_B], b_labels[mask_B]) if mask_B.any() else 0.0
            loss_noisy_A = F.kl_div(F.log_softmax(logits_A[~mask_B], dim=-1), y_soft[~mask_B], reduction='batchmean') if (~mask_B).any() else 0.0
            loss_A = alpha * loss_clean_A + (1 - alpha) * loss_noisy_A
            
            if isinstance(loss_A, torch.Tensor) and loss_A.requires_grad:
                loss_A.backward()
                opt_A.step()
                total_loss_A += loss_A.item()
                
            # --- Update Model B menggunakan subset A ---
            opt_B.zero_grad()
            logits_B = model_B(b_input_ids, b_attention_mask)
            loss_clean_B = F.cross_entropy(logits_B[mask_A], b_labels[mask_A]) if mask_A.any() else 0.0
            loss_noisy_B = F.kl_div(F.log_softmax(logits_B[~mask_A], dim=-1), y_soft[~mask_A], reduction='batchmean') if (~mask_A).any() else 0.0
            loss_B = alpha * loss_clean_B + (1 - alpha) * loss_noisy_B
            
            if isinstance(loss_B, torch.Tensor) and loss_B.requires_grad:
                loss_B.backward()
                opt_B.step()
                total_loss_B += loss_B.item()
                
    return total_loss_A / len(dataloader), total_loss_B / len(dataloader)

def run_experiment():
    base_dir = r"d:\PROJECT\pilot_project"
    
    print("\n--- Mengecek Ketersediaan Input EXP-05 ---")
    data_dir = os.path.join(base_dir, "data")
    dk_dir = os.path.join(data_dir, "domain_knowledge")
    result_dir = os.path.join(base_dir, "result", "exp-05")
    
    required_files = {
        "Train CSV": os.path.join(data_dir, "train_preliminary_500c_100s.csv"),
        "Val CSV": os.path.join(data_dir, "val_preliminary_500c_100s.csv"),
        "Test CSV": os.path.join(data_dir, "test_preliminary_500c_100s.csv"),
        "Prototype Matrix (EXP-02)": os.path.join(dk_dir, "prototype_vectors.npy"),
        "Prototype Labels (EXP-02)": os.path.join(dk_dir, "kbli_enriched.json"),
        "Noise Profile (EXP-01)": os.path.join(base_dir, "result", "exp01_noise_profile", "noise_profile.csv")
    }
    
    missing = []
    for name, path in required_files.items():
        if os.path.exists(path):
            print(f"[V] {name} ditemukan.")
        else:
            print(f"[X] {name} HILANG! -> Path: {path}")
            missing.append(name)
            
    if missing:
        print("\nERROR: Anda masih kekurangan file input dari eksperimen sebelumnya.")
        print("Pastikan EXP-01 (Noise Analysis) dan EXP-02 (Domain Knowledge) sudah dieksekusi sampai selesai.")
        return
        
    print("\nSemua input lengkap. Memulai setup eksperimen...")
    # NOTE: Diteruskan dengan inisialisasi dataset, tokenizer, IndoBERT, dan training loop.

if __name__ == "__main__":
    run_experiment()
