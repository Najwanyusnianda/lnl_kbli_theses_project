import os
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib

# ============================================================
# CONFIGURATION
# ============================================================
CONFIG = {
    "model_name": "TF-IDF + LogisticRegression",
    "max_features": 20000,
    "ngram_range": (1, 2),
    "C": 1.0,
    "max_iter": 1000,
    "seed": 42,
    "data_dir": "/kaggle/input/datasets/najwan24/prelim-noise-kbli",
    "output_dir": "/kaggle/working",
    "save_path": "/kaggle/working/baseline_tfidf_checkpoint"
}

def set_seed(seed):
    np.random.seed(seed)

set_seed(CONFIG["seed"])

# ============================================================
# DATASET LOADING
# ============================================================
def load_data():
    train_path = os.path.join(CONFIG["data_dir"], "train_preliminary_500c_100s.csv")
    val_path = os.path.join(CONFIG["data_dir"],"val_preliminary_500c_100s.csv")
    test_path = os.path.join(CONFIG["data_dir"],"test_preliminary_500c_100s.csv")
    
    if not os.path.exists(train_path):
        print("Kaggle paths not found. Using local paths...")
        local_base = "d:/PROJECT/pilot_project/data"
        train_path = os.path.join(local_base, "train_preliminary_500c_100s.csv")
        val_path = os.path.join(local_base, "val_preliminary_500c_100s.csv")
        test_path = os.path.join(local_base, "test_preliminary_500c_100s.csv")
        # Change to where you want the outputs locally
        CONFIG["output_dir"] = "d:/PROJECT/pilot_project/result/exp-03"
        CONFIG["save_path"] = os.path.join(CONFIG["output_dir"], "checkpoint_tfidf")
        os.makedirs(CONFIG["output_dir"], exist_ok=True)
        os.makedirs(CONFIG["save_path"], exist_ok=True)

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
    
    return train_df, val_df, test_df, label_encoder

# ============================================================
# METRICS & EVALUATION
# ============================================================
def top_k_accuracy(y_true, y_probs, k=3):
    top_k_preds = np.argsort(y_probs, axis=1)[:, -k:]
    correct = sum([1 for i in range(len(y_true)) if y_true[i] in top_k_preds[i]])
    return correct / len(y_true)

# ============================================================
# TRAINING LOOP
# ============================================================
def train():
    print("Loading Data...")
    train_df, val_df, test_df, label_encoder = load_data()
    
    print("Extracting TF-IDF Features...")
    vectorizer = TfidfVectorizer(max_features=CONFIG["max_features"], ngram_range=CONFIG["ngram_range"])
    X_train = vectorizer.fit_transform(train_df['text_joined'].fillna(''))
    X_val = vectorizer.transform(val_df['text_joined'].fillna(''))
    X_test = vectorizer.transform(test_df['text_joined'].fillna(''))
    
    y_train = train_df['label_idx'].values
    y_val = val_df['label_idx'].values
    y_test = test_df['label_idx'].values
    
    print(f"Initializing Model: {CONFIG['model_name']}...")
    # n_jobs=-1 will use all cores for training Logistic Regression
    model = LogisticRegression(C=CONFIG["C"], max_iter=CONFIG["max_iter"], random_state=CONFIG["seed"], n_jobs=-1, multi_class='multinomial')
    
    print("Training Logistic Regression on TF-IDF features...")
    model.fit(X_train, y_train)
    
    # Validation evaluation
    print("Evaluating on Validation Set...")
    val_preds = model.predict(X_val)
    val_f1 = f1_score(y_val, val_preds, average='macro', zero_division=0)
    val_acc = accuracy_score(y_val, val_preds)
    print(f"Validation | Macro F1: {val_f1:.4f} | Accuracy: {val_acc:.4f}")
    
    # Save Model
    os.makedirs(CONFIG["save_path"], exist_ok=True)
    joblib.dump(model, os.path.join(CONFIG["save_path"], "best_model_tfidf.pkl"))
    joblib.dump(vectorizer, os.path.join(CONFIG["save_path"], "tfidf_vectorizer.pkl"))
    print(">> Model and Vectorizer saved!")
    
    # ============================================================
    # EVALUATION ON TEST SET
    # ============================================================
    print("\nEvaluating on Test Set...")
    test_preds = model.predict(X_test)
    test_probs = model.predict_proba(X_test)
    
    test_f1 = f1_score(y_test, test_preds, average='macro', zero_division=0)
    test_acc = accuracy_score(y_test, test_preds)
    test_top3 = top_k_accuracy(y_test, test_probs, k=3)
    test_top5 = top_k_accuracy(y_test, test_probs, k=5)
    
    print(f"TEST RESULTS | Macro F1: {test_f1:.4f} | Accuracy: {test_acc:.4f} | Top-3: {test_top3:.4f} | Top-5: {test_top5:.4f}")
    
    # Save Predictions
    test_df['predicted_idx'] = test_preds
    test_df['predicted_kode'] = label_encoder.inverse_transform(test_preds)
    test_df['prob_top1'] = np.max(test_probs, axis=1)
    
    test_df.to_csv(os.path.join(CONFIG["output_dir"], "baseline_tfidf_predictions.csv"), index=False)
    
    # Save Results JSON
    results_json = {
        "experiment_id": "EXP-03",
        "model_name": "Baseline-TFIDF-LogReg",
        "dataset": "preliminary_500c_100s",
        "metrics": {
            "macro_f1": test_f1,
            "accuracy": test_acc,
            "top3_accuracy": test_top3,
            "top5_accuracy": test_top5
        },
        "training_config": CONFIG
    }
    
    with open(os.path.join(CONFIG["output_dir"], "baseline_tfidf_results.json"), "w") as f:
        json.dump(results_json, f, indent=4)
        
    print("EXP-03 TF-IDF Complete! All artifacts saved.")

if __name__ == "__main__":
    train()
