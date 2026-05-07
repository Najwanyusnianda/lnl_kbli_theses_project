# ============================================================
# EXP-04: LNL Baseline (Co-Teaching Han et al. 2018)
# Tesis: Robust KBLI Classification with LNL
# Dataset: /kaggle/input/kbli-lnl-data/
# Output: /kaggle/working/exp04_lnl_coteaching_han/
# GPU: T4 x2 | RAM: ~30GB
# Estimated runtime: 5-7 jam
# Dependencies: [EXP-01] → noise_analysis_report.json
# ============================================================

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import Dataset, DataLoader, Subset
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
    "batch_size": 64,           # 32 per GPU x2 T4
    "max_seq_len": 128,
    "epochs": 10,
    "epoch_warmup": 2,          # T_k in the schedule
    "warmup_steps": 100,
    "weight_decay": 1e-2,
    "dropout": 0.1,
    "seed_A": 42,
    "seed_B": 123,
    "patience": 3,
    "num_workers": 4,
    "use_amp": True,
    # Set to a float (e.g., 0.2) to override. If None, it will be loaded from EXP-01 output.
    "noise_rate": 0.2,
    "data_dir": "/kaggle/input/kbli-lnl-data",
    "exp01_dir": "/kaggle/input/kbli-lnl-exp01",   # Kaggle dataset from EXP-01 output
    "output_dir": "/kaggle/working/exp04_lnl_coteaching_han",
    "save_path_A": "/kaggle/working/exp04_lnl_coteaching_han/checkpoint_A",
    "save_path_B": "/kaggle/working/exp04_lnl_coteaching_han/checkpoint_B",
}

# ============================================================
# LOAD NOISE RATE FROM EXP-01
# ============================================================
def load_noise_rate():
    """Load noise_rate from EXP-01's noise_analysis_report.json."""
    report_path = os.path.join(CONFIG["exp01_dir"], "noise_analysis_report.json")

    # Fallback for local testing
    if not os.path.exists(report_path):
        local_report = "d:/PROJECT/pilot_project/results/exp01_noise_profile/noise_analysis_report.json"
        if os.path.exists(local_report):
            report_path = local_report
        else:
            raise FileNotFoundError(
                f"\n[ERROR] noise_analysis_report.json NOT FOUND at:\n"
                f"  Kaggle: {os.path.join(CONFIG['exp01_dir'], 'noise_analysis_report.json')}\n"
                f"  Local:  {local_report}\n\n"
                ">> EXP-01 must be completed first. Run exp01_noise_analysis.ipynb "
                "and upload its output as a Kaggle dataset before running EXP-04."
            )

    with open(report_path, "r") as f:
        report = json.load(f)

    noise_rate = report.get("noise_rate")
    if noise_rate is None:
        raise KeyError(
            "[ERROR] 'noise_rate' key not found in noise_analysis_report.json. "
            "Ensure EXP-01 saves this value correctly."
        )

    print(f">> Loaded noise_rate from EXP-01: {noise_rate:.4f} ({noise_rate*100:.2f}%)")
    return noise_rate

# ============================================================
# REPRODUCIBILITY
# ============================================================
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_GPUS = torch.cuda.device_count()
print(f"Device: {DEVICE} | GPUs available: {N_GPUS}")
if N_GPUS > 0:
    for i in range(N_GPUS):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

# ============================================================
# DATASET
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
        encoding = self.tokenizer(
            str(self.texts[idx]),
            add_special_tokens=True,
            max_length=self.max_seq_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(self.labels[idx], dtype=torch.long),
            'index': torch.tensor(idx, dtype=torch.long)
        }

def load_data():
    train_path = os.path.join(CONFIG["data_dir"], "train_preliminary_500c_100s.csv")
    val_path   = os.path.join(CONFIG["data_dir"], "val_preliminary_500c_100s.csv")
    test_path  = os.path.join(CONFIG["data_dir"], "test_preliminary_500c_100s.csv")

    if not os.path.exists(train_path):
        print("Kaggle paths not found. Using local paths...")
        local_base = "d:/PROJECT/pilot_project/data"
        train_path = os.path.join(local_base, "train_preliminary_500c_100s.csv")
        val_path   = os.path.join(local_base, "val_preliminary_500c_100s.csv")
        test_path  = os.path.join(local_base, "test_preliminary_500c_100s.csv")
        CONFIG["output_dir"]  = "d:/PROJECT/pilot_project/results/exp04_lnl_coteaching_han"
        CONFIG["save_path_A"] = os.path.join(CONFIG["output_dir"], "checkpoint_A")
        CONFIG["save_path_B"] = os.path.join(CONFIG["output_dir"], "checkpoint_B")

    os.makedirs(CONFIG["output_dir"],  exist_ok=True)
    os.makedirs(CONFIG["save_path_A"], exist_ok=True)
    os.makedirs(CONFIG["save_path_B"], exist_ok=True)

    train_df = pd.read_csv(train_path)
    val_df   = pd.read_csv(val_path)
    test_df  = pd.read_csv(test_path)

    for df in [train_df, val_df, test_df]:
        df['kbli_level5'] = df['kbli_level5'].astype(str).str.zfill(5)

    label_encoder = LabelEncoder()
    train_df['label_idx'] = label_encoder.fit_transform(train_df['kbli_level5'])
    val_df['label_idx']   = label_encoder.transform(val_df['kbli_level5'])
    test_df['label_idx']  = label_encoder.transform(test_df['kbli_level5'])
    CONFIG["num_classes"] = len(label_encoder.classes_)

    tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"])

    train_dataset = KBLIDataset(train_df['text_joined'].values, train_df['label_idx'].values, tokenizer, CONFIG["max_seq_len"])
    val_dataset   = KBLIDataset(val_df['text_joined'].values,   val_df['label_idx'].values,   tokenizer, CONFIG["max_seq_len"])
    test_dataset  = KBLIDataset(test_df['text_joined'].values,  test_df['label_idx'].values,  tokenizer, CONFIG["max_seq_len"])

    train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True,  num_workers=CONFIG["num_workers"], pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=CONFIG["batch_size"] * 2, shuffle=False, num_workers=CONFIG["num_workers"], pin_memory=True)
    test_loader  = DataLoader(test_dataset,  batch_size=CONFIG["batch_size"] * 2, shuffle=False, num_workers=CONFIG["num_workers"], pin_memory=True)

    return train_loader, val_loader, test_loader, label_encoder, train_dataset, test_df

# ============================================================
# MODEL
# ============================================================
class IndoBERTClassifier(nn.Module):
    def __init__(self, model_name, num_classes, dropout_prob):
        super().__init__()
        self.backbone   = AutoModel.from_pretrained(model_name)
        self.dropout    = nn.Dropout(p=dropout_prob)
        self.classifier = nn.Linear(self.backbone.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(self.dropout(out.pooler_output))

def build_model(seed):
    set_seed(seed)
    model = IndoBERTClassifier(CONFIG["model_name"], CONFIG["num_classes"], CONFIG["dropout"]).to(DEVICE)
    if N_GPUS > 1:
        model = nn.DataParallel(model)
    return model

def get_optimizer(model):
    base = model.module if isinstance(model, nn.DataParallel) else model
    return torch.optim.AdamW([
        {'params': base.backbone.parameters(),   'lr': CONFIG["lr_backbone"], 'weight_decay': CONFIG["weight_decay"]},
        {'params': base.classifier.parameters(), 'lr': CONFIG["lr_head"],     'weight_decay': CONFIG["weight_decay"]}
    ])

# ============================================================
# METRICS
# ============================================================
def top_k_accuracy(y_true, y_probs, k=3):
    top_k = np.argsort(y_probs, axis=1)[:, -k:]
    return sum(1 for i in range(len(y_true)) if y_true[i] in top_k[i]) / len(y_true)

def evaluate(model, dataloader, criterion):
    model.eval()
    total_loss, all_preds, all_labels, all_probs = 0, [], [], []
    with torch.no_grad():
        for batch in dataloader:
            ids   = batch['input_ids'].to(DEVICE)
            mask  = batch['attention_mask'].to(DEVICE)
            labels = batch['label'].to(DEVICE)
            logits = model(ids, mask)
            total_loss += criterion(logits, labels).item()
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.extend(probs)
            all_preds.extend(np.argmax(probs, axis=1))
            all_labels.extend(labels.cpu().numpy())
    return (
        total_loss / len(dataloader),
        f1_score(all_labels, all_preds, average='macro', zero_division=0),
        accuracy_score(all_labels, all_preds),
        np.array(all_probs), np.array(all_preds), np.array(all_labels)
    )

# ============================================================
# TRAINING
# ============================================================
def train():
    # --- 0. Load noise_rate from EXP-01 ---
    if CONFIG["noise_rate"] is None:
        CONFIG["noise_rate"] = load_noise_rate()
    else:
        print(f">> Using hardcoded noise_rate from CONFIG: {CONFIG['noise_rate']:.4f} ({CONFIG['noise_rate']*100:.2f}%)")
        
    noise_rate = CONFIG["noise_rate"]

    print("\nLoading Data...")
    train_loader, val_loader, test_loader, label_encoder, train_dataset, test_df = load_data()
    N_train = len(train_dataset)
    print(f">> Total train samples: {N_train}")

    # --- 1. Init dual networks ---
    print(f"\nInitializing Network A (seed={CONFIG['seed_A']}) ...")
    model_A = build_model(CONFIG["seed_A"])
    print(f"Initializing Network B (seed={CONFIG['seed_B']}) ...")
    model_B = build_model(CONFIG["seed_B"])

    if N_GPUS > 1:
        print(f">> DataParallel across {N_GPUS} GPUs")

    opt_A = get_optimizer(model_A)
    opt_B = get_optimizer(model_B)
    total_steps = len(train_loader) * CONFIG["epochs"]
    sched_A = get_linear_schedule_with_warmup(opt_A, CONFIG["warmup_steps"], total_steps)
    sched_B = get_linear_schedule_with_warmup(opt_B, CONFIG["warmup_steps"], total_steps)
    
    # We need reduction='none' to get per-sample loss for sorting
    criterion_none = nn.CrossEntropyLoss(reduction='none')
    # We still need standard criterion for evaluation
    criterion_mean = nn.CrossEntropyLoss()
    
    scaler_A = GradScaler('cuda', enabled=CONFIG["use_amp"])
    scaler_B = GradScaler('cuda', enabled=CONFIG["use_amp"])

    best_val_f1     = 0.0
    patience_counter = 0
    train_log       = []

    for epoch in range(CONFIG["epochs"]):
        # -----------------------------------------------
        # Step 1: Define the Drop Rate Schedule R(T)
        # -----------------------------------------------
        Tk = CONFIG["epoch_warmup"]
        if Tk == 0:
            keep_rate = 1.0 - noise_rate
        else:
            # epoch is 0-indexed. T from 0 linearly decays until Tk
            keep_rate = 1.0 - min((epoch / Tk) * noise_rate, noise_rate)
            
        print(f"\n[Epoch {epoch+1}/{CONFIG['epochs']}] Keep Rate: {keep_rate:.4f}")

        model_A.train()
        model_B.train()
        
        total_loss_A = 0.0
        total_loss_B = 0.0

        # -----------------------------------------------
        # Step 2: The Training Loop (Mini-batches)
        # -----------------------------------------------
        for batch in tqdm(train_loader, desc=f"  Train Epoch {epoch+1}"):
            ids    = batch['input_ids'].to(DEVICE, non_blocking=True)
            mask   = batch['attention_mask'].to(DEVICE, non_blocking=True)
            labels = batch['label'].to(DEVICE, non_blocking=True)
            
            opt_A.zero_grad()
            opt_B.zero_grad()

            with autocast('cuda', enabled=CONFIG["use_amp"]):
                # Forward Pass
                logits_A = model_A(ids, mask)
                logits_B = model_B(ids, mask)
                
                # Compute per-sample losses
                loss_A = criterion_none(logits_A, labels)
                loss_B = criterion_none(logits_B, labels)
                
                # The "Small-Loss" Selection
                num_keep = int(len(labels) * keep_rate)
                if num_keep == 0:
                    num_keep = 1
                
                _, idx_A = torch.sort(loss_A, descending=False)
                _, idx_B = torch.sort(loss_B, descending=False)
                
                idx_A_clean = idx_A[:num_keep]
                idx_B_clean = idx_B[:num_keep]
                
                # Cross-Updating
                # Model A updated using data selected by Model B
                loss_A_update = loss_A[idx_B_clean].mean()
                # Model B updated using data selected by Model A
                loss_B_update = loss_B[idx_A_clean].mean()
            
            # Backprop Model A
            scaler_A.scale(loss_A_update).backward()
            scaler_A.step(opt_A)
            scaler_A.update()
            sched_A.step()
            total_loss_A += loss_A_update.item()
            
            # Backprop Model B
            scaler_B.scale(loss_B_update).backward()
            scaler_B.step(opt_B)
            scaler_B.update()
            sched_B.step()
            total_loss_B += loss_B_update.item()

        # -----------------------------------------------
        # VALIDATION — ensemble of A and B
        # -----------------------------------------------
        _, val_f1_A, val_acc_A, val_probs_A, _, val_labels = evaluate(model_A, val_loader, criterion_mean)
        _, val_f1_B, val_acc_B, val_probs_B, _, _          = evaluate(model_B, val_loader, criterion_mean)

        ensemble_probs = (val_probs_A + val_probs_B) / 2
        ensemble_preds = np.argmax(ensemble_probs, axis=1)
        val_f1_ens = f1_score(val_labels, ensemble_preds, average='macro', zero_division=0)
        val_acc_ens = accuracy_score(val_labels, ensemble_preds)

        print(f"  Train Loss - A: {total_loss_A/len(train_loader):.4f} | B: {total_loss_B/len(train_loader):.4f}")
        print(f"  Val F1 — A: {val_f1_A:.4f} | B: {val_f1_B:.4f} | Ensemble: {val_f1_ens:.4f} | Acc: {val_acc_ens:.4f}")

        train_log.append({
            "epoch": epoch + 1,
            "keep_rate": keep_rate,
            "train_loss_A": total_loss_A / len(train_loader),
            "train_loss_B": total_loss_B / len(train_loader),
            "val_f1_A": val_f1_A,
            "val_f1_B": val_f1_B,
            "val_f1_ensemble": val_f1_ens,
            "val_acc_ensemble": val_acc_ens,
        })

        # Early stopping on ensemble F1
        if val_f1_ens > best_val_f1:
            best_val_f1 = val_f1_ens
            patience_counter = 0
            torch.save(model_A.state_dict(), os.path.join(CONFIG["save_path_A"], "best_model.pth"))
            torch.save(model_B.state_dict(), os.path.join(CONFIG["save_path_B"], "best_model.pth"))
            print("  >> Best models saved!")
        else:
            patience_counter += 1
            if patience_counter >= CONFIG["patience"]:
                print(f"  Early stopping patience reached at epoch {epoch+1}, but continuing for research purposes.")
                
    # Save last models
    torch.save(model_A.state_dict(), os.path.join(CONFIG["save_path_A"], "last_model.pth"))
    torch.save(model_B.state_dict(), os.path.join(CONFIG["save_path_B"], "last_model.pth"))
    print(">> Last models saved!")

    pd.DataFrame(train_log).to_csv(os.path.join(CONFIG["output_dir"], "coteaching_han_train_log.csv"), index=False)

    # ============================================================
    # FINAL EVALUATION ON TEST SET
    # ============================================================
    print("\nLoading last checkpoints for test evaluation...")
    model_A.load_state_dict(torch.load(os.path.join(CONFIG["save_path_A"], "last_model.pth"), map_location=DEVICE))
    model_B.load_state_dict(torch.load(os.path.join(CONFIG["save_path_B"], "last_model.pth"), map_location=DEVICE))

    _, _, _, probs_A, _, test_labels = evaluate(model_A, test_loader, criterion_mean)
    _, _, _, probs_B, _, _           = evaluate(model_B, test_loader, criterion_mean)

    ensemble_probs = (probs_A + probs_B) / 2
    test_preds = np.argmax(ensemble_probs, axis=1)
    test_f1  = f1_score(test_labels, test_preds, average='macro', zero_division=0)
    test_acc = accuracy_score(test_labels, test_preds)
    test_top3 = top_k_accuracy(test_labels, ensemble_probs, k=3)
    test_top5 = top_k_accuracy(test_labels, ensemble_probs, k=5)

    print(f"TEST RESULTS | Macro F1: {test_f1:.4f} | Accuracy: {test_acc:.4f} | Top-3: {test_top3:.4f} | Top-5: {test_top5:.4f}")

    test_df['predicted_kode'] = label_encoder.inverse_transform(test_preds)
    test_df['prob_top1']      = np.max(ensemble_probs, axis=1)
    test_df.to_csv(os.path.join(CONFIG["output_dir"], "coteaching_han_predictions.csv"), index=False)

    results_json = {
        "experiment_id": "EXP-04",
        "model_name": "LNL-CoTeaching-Han-Baseline",
        "dataset": "preliminary_500c_100s",
        "noise_rate_used": noise_rate,
        "metrics": {
            "macro_f1": test_f1,
            "accuracy": test_acc,
            "top3_accuracy": test_top3,
            "top5_accuracy": test_top5
        },
        "training_config": CONFIG
    }
    with open(os.path.join(CONFIG["output_dir"], "coteaching_han_results.json"), "w") as f:
        json.dump(results_json, f, indent=4)

    print("EXP-04 Co-Teaching Han Baseline Complete! All artifacts saved.")

if __name__ == "__main__":
    train()
