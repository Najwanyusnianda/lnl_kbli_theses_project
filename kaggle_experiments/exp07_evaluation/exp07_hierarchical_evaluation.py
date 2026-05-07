import pandas as pd
import numpy as np
import os
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# ─────────────────────────────────────────────────────────────────────────────
# Core: evaluate a single prediction file
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_predictions(pred_path, codebook_path, output_dir, exp_name="exp-03"):
    print(f"\n{'='*60}")
    print(f"Evaluating: {exp_name}")
    print(f"  Predictions : {pred_path}")
    print(f"  Output dir  : {output_dir}")
    print(f"{'='*60}")

    df_pred = pd.read_csv(pred_path)

    # Standardise column names
    # Support both 'kbli_level5' (train/val splits) and 'true_kode' variants
    if 'kbli_level5' in df_pred.columns:
        df_pred['true_lv5'] = df_pred['kbli_level5'].astype(str).str.zfill(5)
    elif 'true_kode' in df_pred.columns:
        df_pred['true_lv5'] = df_pred['true_kode'].astype(str).str.zfill(5)
    else:
        raise KeyError(f"Cannot find ground-truth column in {pred_path}. "
                       "Expected 'kbli_level5' or 'true_kode'.")

    df_pred['pred_lv5'] = df_pred['predicted_kode'].astype(str).str.zfill(5)

    # Load codebook
    df_codebook = pd.read_csv(codebook_path, dtype={'code_lv5': str})
    df_codebook['code_lv5'] = df_codebook['code_lv5'].str.zfill(5)
    lv5_to_lv1   = dict(zip(df_codebook['code_lv5'], df_codebook['code_lv1']))
    lv5_to_desc  = dict(zip(df_codebook['code_lv5'], df_codebook['title_lv5']))

    # Build hierarchy columns (lv2/3/4 derived from 5-digit code)
    for prefix in ['true', 'pred']:
        col = f'{prefix}_lv5'
        df_pred[f'{prefix}_lv1'] = df_pred[col].map(lv5_to_lv1)
        df_pred[f'{prefix}_lv2'] = df_pred[col].str[:2]
        df_pred[f'{prefix}_lv3'] = df_pred[col].str[:3]
        df_pred[f'{prefix}_lv4'] = df_pred[col].str[:4]

    os.makedirs(output_dir, exist_ok=True)

    # ── 1. Hierarchical metrics ───────────────────────────────────────────
    print("\n=== Hierarchical Metrics ===")
    hier_rows = []
    for level in ['lv1', 'lv2', 'lv3', 'lv4', 'lv5']:
        tc, pc = f'true_{level}', f'pred_{level}'
        acc = accuracy_score(df_pred[tc], df_pred[pc])
        _, _, macro_f1, _ = precision_recall_fscore_support(
            df_pred[tc], df_pred[pc], average='macro', zero_division=0)
        _, _, weighted_f1, _ = precision_recall_fscore_support(
            df_pred[tc], df_pred[pc], average='weighted', zero_division=0)
        print(f"  Level {level}: Acc={acc:.4f}  Macro F1={macro_f1:.4f}  Weighted F1={weighted_f1:.4f}")
        hier_rows.append({'Level': level, 'Accuracy': acc,
                          'Macro_F1': macro_f1, 'Weighted_F1': weighted_f1})

    df_hier = pd.DataFrame(hier_rows)
    df_hier.to_csv(os.path.join(output_dir, f'{exp_name}_hierarchical_metrics.csv'), index=False)

    # ── 2. Level-5 overall summary ───────────────────────────────────────
    prec, rec, f1, _ = precision_recall_fscore_support(
        df_pred['true_lv5'], df_pred['pred_lv5'], average='macro', zero_division=0)
    _, _, w_f1, _ = precision_recall_fscore_support(
        df_pred['true_lv5'], df_pred['pred_lv5'], average='weighted', zero_division=0)

    summary_path = os.path.join(output_dir, f'{exp_name}_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(f"Experiment : {exp_name}\n")
        f.write(f"Predictions: {pred_path}\n\n")
        f.write("=== Hierarchical Metrics ===\n")
        for row in hier_rows:
            f.write(f"  Level {row['Level']}: Acc={row['Accuracy']:.4f}  "
                    f"Macro F1={row['Macro_F1']:.4f}  "
                    f"Weighted F1={row['Weighted_F1']:.4f}\n")
        f.write("\n=== Level-5 Overall (Macro) ===\n")
        f.write(f"  Precision : {prec:.4f}\n")
        f.write(f"  Recall    : {rec:.4f}\n")
        f.write(f"  Macro F1  : {f1:.4f}\n")
        f.write(f"  Weighted F1: {w_f1:.4f}\n")

    print(f"\n  Macro F1  : {f1:.4f}")
    print(f"  Weighted F1: {w_f1:.4f}")
    print(f"  Summary saved → {summary_path}")

    # ── 3. Error analysis ────────────────────────────────────────────────
    errors_df = df_pred[df_pred['true_lv5'] != df_pred['pred_lv5']].copy()
    errors_df['true_desc'] = errors_df['true_lv5'].map(lv5_to_desc)
    errors_df['pred_desc'] = errors_df['pred_lv5'].map(lv5_to_desc)

    keep_cols = ['row_id', 'text_joined', 'category',
                 'prob_top1', 'true_lv5', 'true_desc', 'pred_lv5', 'pred_desc']
    errors_df = errors_df[[c for c in keep_cols if c in errors_df.columns]]

    errors_path = os.path.join(output_dir, f'{exp_name}_errors.csv')
    errors_df.to_csv(errors_path, index=False)
    print(f"  Error file  → {errors_path} ({len(errors_df):,} misclassifications)")


# ─────────────────────────────────────────────────────────────────────────────
# Disagreement analysis between two experiments
# ─────────────────────────────────────────────────────────────────────────────

def compute_disagreement(pred_path1, pred_path2, codebook_path, output_dir,
                         name1="exp-03-std", name2="exp-04"):
    print(f"\n{'='*60}")
    print(f"Disagreement: {name1} vs {name2}")
    print(f"{'='*60}")

    df1 = pd.read_csv(pred_path1)
    df2 = pd.read_csv(pred_path2)

    # Align on row_id if available
    if 'row_id' in df1.columns and 'row_id' in df2.columns:
        df1 = df1.set_index('row_id')
        df2 = df2.set_index('row_id')
        df  = df1[['text_joined', 'kbli_level5', 'predicted_kode']].join(
              df2[['predicted_kode']], lsuffix=f'_{name1}', rsuffix=f'_{name2}')
    else:
        df = df1[['text_joined', 'kbli_level5']].copy()
        df[f'predicted_kode_{name1}'] = df1['predicted_kode'].values
        df[f'predicted_kode_{name2}'] = df2['predicted_kode'].values

    df['true_lv5']           = df['kbli_level5'].astype(str).str.zfill(5)
    df[f'pred_{name1}']      = df[f'predicted_kode_{name1}'].astype(str).str.zfill(5)
    df[f'pred_{name2}']      = df[f'predicted_kode_{name2}'].astype(str).str.zfill(5)

    df_codebook = pd.read_csv(codebook_path, dtype={'code_lv5': str})
    df_codebook['code_lv5'] = df_codebook['code_lv5'].str.zfill(5)
    lv5_to_desc = dict(zip(df_codebook['code_lv5'], df_codebook['title_lv5']))

    df['true_desc']          = df['true_lv5'].map(lv5_to_desc)
    df[f'desc_{name1}']     = df[f'pred_{name1}'].map(lv5_to_desc)
    df[f'desc_{name2}']     = df[f'pred_{name2}'].map(lv5_to_desc)

    dis = df[df[f'pred_{name1}'] != df[f'pred_{name2}']].copy()
    dis[f'{name1}_correct'] = dis[f'pred_{name1}'] == dis['true_lv5']
    dis[f'{name2}_correct'] = dis[f'pred_{name2}'] == dis['true_lv5']

    cols = ['text_joined', 'true_lv5', 'true_desc',
            f'pred_{name1}', f'desc_{name1}', f'{name1}_correct',
            f'pred_{name2}', f'desc_{name2}', f'{name2}_correct']
    dis  = dis[cols]

    out_path = os.path.join(output_dir, f'{name1}_vs_{name2}_disagreements.csv')
    dis.to_csv(out_path, index=(dis.index.name == 'row_id'))

    total = len(df)
    n_dis = len(dis)
    n1_wins = dis[dis[f'{name1}_correct'] & ~dis[f'{name2}_correct']].shape[0]
    n2_wins = dis[dis[f'{name2}_correct'] & ~dis[f'{name1}_correct']].shape[0]
    print(f"  Total samples    : {total:,}")
    print(f"  Disagreements    : {n_dis:,} ({n_dis/total*100:.1f}%)")
    print(f"  {name1} wins     : {n1_wins:,}")
    print(f"  {name2} wins     : {n2_wins:,}")
    print(f"  Saved → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Training Log Comparison
# ─────────────────────────────────────────────────────────────────────────────

def compare_train_logs(log_paths: dict, output_dir: str):
    """
    Merge training logs from multiple experiments into one CSV & print summary.

    log_paths  : {exp_name: path_to_train_log.csv}
    
    Normalises columns across two log schemas:
      - exp-03 schema : epoch | train_loss | val_loss | val_macro_f1 | val_accuracy
      - exp-04 schema : epoch | keep_rate  | train_loss_A | train_loss_B |
                        val_f1_A | val_f1_B | val_f1_ensemble | val_acc_ensemble
    
    Unified output columns: epoch | train_loss | val_macro_f1 | val_accuracy
    (For exp-04, averages loss_A/B and uses ensemble F1/accuracy.)
    """
    print(f"\n{'='*60}")
    print("Training Log Comparison")
    print(f"{'='*60}")

    unified_rows = []   # list of dicts for the merged CSV
    summaries    = []   # one row per experiment for the summary table

    for exp_name, log_path in log_paths.items():
        if not os.path.exists(log_path):
            print(f"  [SKIP] {exp_name}: not found → {log_path}")
            continue

        df = pd.read_csv(log_path)

        # ── Normalise to unified schema ────────────────────────────────
        if 'val_f1_ensemble' in df.columns:            # exp-04 schema
            df['train_loss']   = (df['train_loss_A'] + df['train_loss_B']) / 2
            df['val_macro_f1'] = df['val_f1_ensemble']
            df['val_accuracy'] = df['val_acc_ensemble']
            extra_cols = ['keep_rate', 'train_loss_A', 'train_loss_B',
                          'val_f1_A', 'val_f1_B', 'val_f1_ensemble', 'val_acc_ensemble']
        else:                                           # exp-03 schema
            extra_cols = ['val_loss']

        norm = df[['epoch', 'train_loss', 'val_macro_f1', 'val_accuracy']].copy()
        norm.insert(0, 'exp', exp_name)

        # Carry extra columns if present (for richer CSV)
        for c in extra_cols:
            if c in df.columns:
                norm[c] = df[c].values

        unified_rows.append(norm)

        # ── Per-experiment summary ─────────────────────────────────────
        best_idx   = df['val_macro_f1'].idxmax()
        best_epoch = df.loc[best_idx, 'epoch']
        best_f1    = df.loc[best_idx, 'val_macro_f1']
        best_acc   = df.loc[best_idx, 'val_accuracy']
        final_loss = df['train_loss'].iloc[-1]
        n_epochs   = len(df)

        summaries.append({
            'Experiment'      : exp_name,
            'Epochs'          : n_epochs,
            'Best Epoch'      : int(best_epoch),
            'Best Val F1'     : round(best_f1, 4),
            'Best Val Acc'    : round(best_acc, 4),
            'Final Train Loss': round(final_loss, 4),
        })
        print(f"  {exp_name:30s}  epochs={n_epochs}  best_epoch={int(best_epoch)}"
              f"  best_f1={best_f1:.4f}  best_acc={best_acc:.4f}")

    if not unified_rows:
        print("  No logs found — skipping.")
        return

    # ── Save merged CSV ────────────────────────────────────────────────
    merged = pd.concat(unified_rows, ignore_index=True)
    merged_path = os.path.join(output_dir, "train_log_comparison.csv")
    merged.to_csv(merged_path, index=False)
    print(f"\n  Merged log saved → {merged_path}")

    # ── Save & print summary table ─────────────────────────────────────
    df_summary = pd.DataFrame(summaries)
    summary_path = os.path.join(output_dir, "train_log_summary.csv")
    df_summary.to_csv(summary_path, index=False)

    print("\n  === Summary Table ===")
    print(df_summary.to_string(index=False))
    print(f"\n  Summary saved → {summary_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    BASE    = r"d:\PROJECT\pilot_project"
    EXP03   = os.path.join(BASE, "result", "exp-03")
    EXP04   = os.path.join(BASE, "result", "exp-04")
    CODEBOOK = os.path.join(BASE, "data", "kbli_codebook_final.csv")
    OUT07   = os.path.join(BASE, "result", "exp-07")

    # ── Prediction paths ──────────────────────────────────────────────
    # Naming convention: exp-{no}-{variant}[-{hyperparam_tag}]
    # Hyperparameter variants (e.g., early stopping) cukup sebagai suffix,
    # tidak perlu subfolder tambahan — file sudah ada dalam folder yang sama.
    paths = {
        "exp-03-tfidf"          : os.path.join(EXP03, "tfidf",    "baseline_tfidf_predictions.csv"),
        "exp-03-std"            : os.path.join(EXP03, "standard", "baseline_std_predictions.csv"),
        "exp-03-smoothing"      : os.path.join(EXP03, "smoothing","baseline_smoothing_predictions.csv"),
        "exp-03-smoothing-es"   : os.path.join(EXP03, "smoothing","baseline_smoothing_predictions_early_stop.csv"),
        "exp-03-smoothing-es1e3"   : os.path.join(EXP03, "smoothing","baseline_smoothing_predictions_early_stop_1e3.csv"),
        "exp-04"                : os.path.join(EXP04,             "coteaching_han_predictions.csv"),
    }

    # ── Evaluate all experiments ──────────────────────────────────────
    for exp_name, pred_path in paths.items():
        if not os.path.exists(pred_path):
            print(f"\n[SKIP] {exp_name}: file not found → {pred_path}")
            continue
        evaluate_predictions(pred_path, CODEBOOK, OUT07, exp_name=exp_name)

    # ── Disagreement analyses ──────────────────────────────────────────
    # 1. Standard baseline vs Co-Teaching (perbandingan utama)
    compute_disagreement(
        paths["exp-03-std"], paths["exp-04"],
        CODEBOOK, OUT07,
        name1="exp-03-std", name2="exp-04"
    )
    # 2. Smoothing (full) vs Co-Teaching
    compute_disagreement(
        paths["exp-03-smoothing"], paths["exp-04"],
        CODEBOOK, OUT07,
        name1="exp-03-smoothing", name2="exp-04"
    )
    # 3. Smoothing full vs Smoothing early-stop (hyperparameter comparison)
    compute_disagreement(
        paths["exp-03-smoothing"], paths["exp-03-smoothing-es"],
        CODEBOOK, OUT07,
        name1="exp-03-smoothing", name2="exp-03-smoothing-es"
    )

    compute_disagreement(
        paths["exp-03-smoothing-es"], paths["exp-03-smoothing-es1e3"],
        CODEBOOK, OUT07,
        name1="exp-03-smoothing-es", name2="exp-03-smoothing-es1e3"
    )

    print("\n\nAll evaluations complete. Results in:", OUT07)
