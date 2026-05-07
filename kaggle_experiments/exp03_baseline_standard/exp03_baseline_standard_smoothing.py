# ============================================================
# EXP-03: Baseline Standar (IndoBERT + Label Smoothing)
# Tesis: Robust KBLI Classification with LNL
# Dataset: /kaggle/input/kbli-lnl-data/
# Output: /kaggle/working/
# GPU: P100/T4 16GB | RAM: ~30GB
# Estimated runtime: 3-4 jam
# Dependencies: []
# ============================================================

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, accuracy_score
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

# ============================================================
# CONFIGURATION
# ============================================================
CONFIG = {
    "model_name": "indobenchmark/indobert-base-p1",
    "lr_backbone": 2e-5,
    "lr_head": 1e-2,
    "batch_size": 64,          # Doubled: 32 per GPU x2 T4
    "max_seq_len": 128,
    "epochs": 10,
    "warmup_steps": 100,
    "weight_decay": 1e-2,
    "dropout": 0.1,
    "label_smoothing": 0.1,    # Ditambahkan untuk Label Smoothing
    "seed": 42,
    "patience": 3,
    "num_workers": 4,          # Parallel data loading
    "use_amp": True,           # Mixed precision (FP16)
    "data_dir": "/kaggle/input/datasets/najwan24/prelim-noise-kbli",
    "output_dir": "/kaggle/working",
    "save_path": "/kaggle/working/baseline_smoothing_checkpoint"
}

# Reproducibility
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True

set_seed(CONFIG["seed"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_GPUS = torch.cuda.device_count()
print(f"Device: {DEVICE} | GPUs available: {N_GPUS}")
if N_GPUS > 0:
    for i in range(N_GPUS):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

# ============================================================
# DATASET & DATALOADER
# ============================================================
class KBLIDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_seq_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_seq_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }

def load_data():
    train_path = os.path.join(CONFIG["data_dir"], "train_preliminary_500c_100s.csv")
    val_path = os.path.join(CONFIG["data_dir"],"val_preliminary_500c_100s.csv")
    test_path = os.path.join(CONFIG["data_dir"],"test_preliminary_500c_100s.csv")
    
    # Fallback paths for local testing
    if not os.path.exists(train_path):
        print("Kaggle paths not found. Using local paths...")
        local_base = "d:/PROJECT/pilot_project/data"
        train_path = os.path.join(local_base, "train_preliminary_500c_100s.csv")
        val_path = os.path.join(local_base, "val_preliminary_500c_100s.csv")
        test_path = os.path.join(local_base, "test_preliminary_500c_100s.csv")
        CONFIG["output_dir"] = "d:/PROJECT/pilot_project/results/exp03_baseline"
        CONFIG["save_path"] = os.path.join(CONFIG["output_dir"], "smoothing_checkpoint")
        os.makedirs(CONFIG["output_dir"], exist_ok=True)

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)
    
    # Format KBLI code
    train_df['kbli_level5'] = train_df['kbli_level5'].astype(str).str.zfill(5)
    val_df['kbli_level5'] = val_df['kbli_level5'].astype(str).str.zfill(5)
    test_df['kbli_level5'] = test_df['kbli_level5'].astype(str).str.zfill(5)
    
    label_encoder = LabelEncoder()
    train_df['label_idx'] = label_encoder.fit_transform(train_df['kbli_level5'])
    val_df['label_idx'] = label_encoder.transform(val_df['kbli_level5'])
    test_df['label_idx'] = label_encoder.transform(test_df['kbli_level5'])
    
    CONFIG["num_classes"] = len(label_encoder.classes_)
    
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"])
    
    train_dataset = KBLIDataset(train_df['text_joined'].values, train_df['label_idx'].values, tokenizer, CONFIG["max_seq_len"])
    val_dataset = KBLIDataset(val_df['text_joined'].values, val_df['label_idx'].values, tokenizer, CONFIG["max_seq_len"])
    test_dataset = KBLIDataset(test_df['text_joined'].values, test_df['label_idx'].values, tokenizer, CONFIG["max_seq_len"])
    
    train_loader = DataLoader(
        train_dataset, batch_size=CONFIG["batch_size"], shuffle=True,
        num_workers=CONFIG["num_workers"], pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=CONFIG["batch_size"] * 2, shuffle=False,
        num_workers=CONFIG["num_workers"], pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=CONFIG["batch_size"] * 2, shuffle=False,
        num_workers=CONFIG["num_workers"], pin_memory=True
    )
    
    return train_loader, val_loader, test_loader, label_encoder, test_df

# ============================================================
# MODEL DEFINITION
# ============================================================
class IndoBERTClassifier(nn.Module):
    def __init__(self, model_name, num_classes, dropout_prob):
        super(IndoBERTClassifier, self).__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(p=dropout_prob)
        self.classifier = nn.Linear(self.backbone.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        return logits

# ============================================================
# METRICS & EVALUATION
# ============================================================
def top_k_accuracy(y_true, y_probs, k=3):
    top_k_preds = np.argsort(y_probs, axis=1)[:, -k:]
    correct = sum([1 for i in range(len(y_true)) if y_true[i] in top_k_preds[i]])
    return correct / len(y_true)

def evaluate(model, dataloader, criterion):
    model.eval()
    total_loss = 0
    all_preds, all_labels, all_probs = [], [], []
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['label'].to(DEVICE)
            
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            total_loss += loss.item()
            
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            
    val_loss = total_loss / len(dataloader)
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    acc = accuracy_score(all_labels, all_preds)
    
    return val_loss, macro_f1, acc, np.array(all_probs), np.array(all_preds), np.array(all_labels)

# ============================================================
# TRAINING LOOP
# ============================================================
def train():
    print("Loading Data...")
    train_loader, val_loader, test_loader, label_encoder, test_df = load_data()
    
    print(f"Initializing Model (Num Classes: {CONFIG['num_classes']})...")
    model = IndoBERTClassifier(CONFIG["model_name"], CONFIG["num_classes"], CONFIG["dropout"]).to(DEVICE)
    
    # Wrap model with DataParallel if multiple GPUs are available
    if N_GPUS > 1:
        print(f">> Using DataParallel across {N_GPUS} GPUs")
        model = nn.DataParallel(model)
    
    # Differential Learning Rates (sesuai literatur)
    # Access underlying module if wrapped in DataParallel
    base_model = model.module if isinstance(model, nn.DataParallel) else model
    optimizer_grouped_parameters = [
        {'params': base_model.backbone.parameters(), 'lr': CONFIG["lr_backbone"], 'weight_decay': CONFIG["weight_decay"]},
        {'params': base_model.classifier.parameters(), 'lr': CONFIG["lr_head"], 'weight_decay': CONFIG["weight_decay"]}
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters)
    
    total_steps = len(train_loader) * CONFIG["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=CONFIG["warmup_steps"], num_training_steps=total_steps)
    
    # ============================================================
    # MENGGUNAKAN LABEL SMOOTHING
    # ============================================================
    criterion = nn.CrossEntropyLoss(label_smoothing=CONFIG["label_smoothing"])
    
    scaler = GradScaler('cuda', enabled=CONFIG["use_amp"])  # AMP scaler for FP16
    
    best_val_f1 = 0.0
    patience_counter = 0
    train_log = []
    
    print("Starting Training...")
    for epoch in range(CONFIG["epochs"]):
        model.train()
        total_train_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['epochs']}"):
            optimizer.zero_grad()
            
            input_ids = batch['input_ids'].to(DEVICE, non_blocking=True)
            attention_mask = batch['attention_mask'].to(DEVICE, non_blocking=True)
            labels = batch['label'].to(DEVICE, non_blocking=True)
            
            # Mixed Precision forward pass
            with autocast('cuda', enabled=CONFIG["use_amp"]):
                logits = model(input_ids, attention_mask)
                loss = criterion(logits, labels)
            
            # AMP backward pass
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            
            total_train_loss += loss.item()
            
        avg_train_loss = total_train_loss / len(train_loader)
        val_loss, val_f1, val_acc, _, _, _ = evaluate(model, val_loader, criterion)
        
        print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | Val F1: {val_f1:.4f} | Val Acc: {val_acc:.4f}")
        
        train_log.append({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": val_loss,
            "val_macro_f1": val_f1,
            "val_accuracy": val_acc
        })
        
        # Early Stopping logic kept for logging best model, but we don't break
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            os.makedirs(CONFIG["save_path"], exist_ok=True)
            torch.save(model.state_dict(), os.path.join(CONFIG["save_path"], "best_model.pth"))
            print(">> Best model saved!")
        else:
            patience_counter += 1
            if patience_counter >= CONFIG["patience"]:
                print(f"Early stopping patience reached at epoch {epoch+1}, but continuing for research purposes.")
                
    # Save last model
    torch.save(model.state_dict(), os.path.join(CONFIG["save_path"], "last_model.pth"))
    print(">> Last model saved!")
                
    pd.DataFrame(train_log).to_csv(os.path.join(CONFIG["output_dir"], "baseline_smoothing_train_log.csv"), index=False)
    
    # ============================================================
    # EVALUATION ON TEST SET
    # ============================================================
    print("\nLoading Last Model for Test Evaluation...")
    model.load_state_dict(torch.load(os.path.join(CONFIG["save_path"], "last_model.pth"), map_location=DEVICE))
    
    test_loss, test_f1, test_acc, test_probs, test_preds, test_labels = evaluate(model, test_loader, criterion)
    test_top3 = top_k_accuracy(test_labels, test_probs, k=3)
    test_top5 = top_k_accuracy(test_labels, test_probs, k=5)
    
    print(f"TEST RESULTS | Macro F1: {test_f1:.4f} | Accuracy: {test_acc:.4f} | Top-3: {test_top3:.4f} | Top-5: {test_top5:.4f}")
    
    # Save Predictions
    test_df['predicted_idx'] = test_preds
    test_df['predicted_kode'] = label_encoder.inverse_transform(test_preds)
    test_df['prob_top1'] = np.max(test_probs, axis=1)
    
    test_df.to_csv(os.path.join(CONFIG["output_dir"], "baseline_smoothing_predictions.csv"), index=False)
    
    # Save Results JSON
    results_json = {
        "experiment_id": "EXP-03",
        "model_name": "Baseline-IndoBERT-LabelSmoothing",
        "dataset": "preliminary_500c_100s",
        "metrics": {
            "macro_f1": test_f1,
            "accuracy": test_acc,
            "top3_accuracy": test_top3,
            "top5_accuracy": test_top5
        },
        "training_config": CONFIG
    }
    
    with open(os.path.join(CONFIG["output_dir"], "baseline_smoothing_results.json"), "w") as f:
        json.dump(results_json, f, indent=4)
        
    print("EXP-03 Smoothing Complete! All artifacts saved.")

if __name__ == "__main__":
    train()
