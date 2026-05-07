"""
compare_train_logs.py
=====================
Auto-scan seluruh folder result/ untuk file yang mengandung kata "train_log"
(format CSV maupun JSON), normalkan kolom, lalu hasilkan:

  1. output/trainlog_comparison_all.csv   <- tabel gabungan semua epoch semua eksperimen
  2. output/trainlog_best_summary.csv     <- 1 baris per eksperimen (best epoch by val_f1)
  3. output/trainlog_comparison.png       <- plot 3-panel perbandingan

Penggunaan:
    python compare_train_logs.py
"""

import json
import sys
import warnings
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parents[2]   # pilot_project/
RESULT_DIR = BASE_DIR / "result"
OUTPUT_DIR = RESULT_DIR / "exp-07"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# Colour palette (cycled jika file lebih dari 6)
# ─────────────────────────────────────────────────────────────
PALETTE = [
    "#4C9BE8", "#F4A261", "#2ECC71", "#E74C3C",
    "#9B59B6", "#1ABC9C", "#F39C12", "#3498DB",
]
MARKERS    = ["o", "s", "^", "D", "v", "P", "X", "*"]
LINESTYLES = ["-", "--", "-.", ":", "-", "--", "-.", ":"]


# ─────────────────────────────────────────────────────────────
# Deteksi skema kolom & normalisasi
# ─────────────────────────────────────────────────────────────

def _detect_and_normalize(df: pd.DataFrame, filepath: Path) -> pd.DataFrame:
    """
    Normalkan berbagai skema kolom menjadi kolom standar:
        epoch | train_loss | val_f1 | val_accuracy
    Mendukung:
      - baseline   : epoch, train_loss, val_loss, val_macro_f1, val_accuracy
      - coteaching : epoch, keep_rate, train_loss_A, train_loss_B,
                     val_f1_A, val_f1_B, val_f1_ensemble, val_acc_ensemble
      - json list  : list of dict (sudah diubah ke DataFrame sebelum masuk sini)
    """
    cols = set(df.columns.str.strip().str.lower())

    # ── Co-Teaching schema ──
    if "train_loss_a" in cols and "val_f1_ensemble" in cols:
        df = df.rename(columns=str.lower)
        df["train_loss"]  = (df["train_loss_a"] + df["train_loss_b"]) / 2
        df["val_f1"]      = df["val_f1_ensemble"]
        df["val_accuracy"] = df.get("val_acc_ensemble", pd.Series(dtype=float))

    # ── Baseline schema ──
    elif "val_macro_f1" in cols:
        df = df.rename(columns=str.lower)
        df["val_f1"] = df["val_macro_f1"]

    # ── Kalau ada kolom val_f1 langsung (json custom) ──
    elif "val_f1" in cols:
        df = df.rename(columns=str.lower)

    else:
        raise ValueError(
            f"Skema kolom tidak dikenal di '{filepath.name}': {list(df.columns)}"
        )

    # pastikan kolom wajib ada
    for c in ("epoch", "train_loss", "val_f1"):
        if c not in df.columns:
            raise KeyError(f"Kolom '{c}' tidak ada di '{filepath.name}'")

    if "val_accuracy" not in df.columns:
        df["val_accuracy"] = float("nan")

    return df[["epoch", "train_loss", "val_f1", "val_accuracy"]].copy()


def load_file(filepath: Path) -> pd.DataFrame:
    """Load CSV atau JSON dan kembalikan DataFrame ternormalisasi."""
    ext = filepath.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(filepath).dropna(how="all")
    elif ext in (".json", ".jsonl"):
        with open(filepath, encoding="utf-8") as f:
            raw = json.load(f)
        # dukung: list-of-dict  {"history": [...]}  {"log": [...]}
        if isinstance(raw, list):
            df = pd.DataFrame(raw)
        elif isinstance(raw, dict):
            for key in ("history", "log", "train_log", "epochs"):
                if key in raw and isinstance(raw[key], list):
                    df = pd.DataFrame(raw[key])
                    break
            else:
                df = pd.DataFrame([raw])  # single-record dict
        else:
            raise ValueError(f"Format JSON tidak dikenal: {filepath.name}")
        df = df.dropna(how="all")
    else:
        raise ValueError(f"Ekstensi tidak didukung: {ext}")

    return _detect_and_normalize(df, filepath)


# ─────────────────────────────────────────────────────────────
# Auto-scan file train_log
# ─────────────────────────────────────────────────────────────

def discover_train_logs(root: Path) -> list[Path]:
    """Cari semua file CSV/JSON yang namanya mengandung 'train_log'."""
    found = sorted(
        p for p in root.rglob("*")
        if "train_log" in p.name.lower()
        and p.suffix.lower() in (".csv", ".json", ".jsonl")
        and p.is_file()
    )
    return found


discovered = discover_train_logs(RESULT_DIR)

if not discovered:
    print(f"[ERROR] Tidak ada file train_log di: {RESULT_DIR}")
    sys.exit(1)

print(f"\nDitemukan {len(discovered)} file train_log:\n")
for p in discovered:
    rel = p.relative_to(BASE_DIR)
    print(f"  {rel}")
print()


# ─────────────────────────────────────────────────────────────
# Load & tag semua file
# ─────────────────────────────────────────────────────────────

def make_label(path: Path) -> str:
    """
    Buat label eksperimen dari nama file + parent folder.
    Contoh: result/exp-03/smoothing/baseline_smoothing_train_log_early_stop_1e3.csv
         -> exp-03/smoothing | baseline_smoothing_train_log_early_stop_1e3
    """
    try:
        rel_parts = path.relative_to(RESULT_DIR).parts
        # exp_folder/subfolder kalau ada sub
        if len(rel_parts) >= 3:
            prefix = "/".join(rel_parts[:-1])   # e.g. exp-03/smoothing
        else:
            prefix = rel_parts[0]               # e.g. exp-04
        stem = path.stem
        return f"{prefix} | {stem}"
    except ValueError:
        return path.stem


all_records = []   # untuk combined CSV (semua epoch)
meta_list   = []   # metadata per file (warna dll.)
load_errors = []

for i, fpath in enumerate(discovered):
    label = make_label(fpath)
    try:
        df = load_file(fpath)
        df.insert(0, "experiment", label)
        df.insert(1, "source_file", str(fpath.relative_to(BASE_DIR)))
        all_records.append(df)

        meta_list.append({
            "label":     label,
            "df":        df,
            "color":     PALETTE[i % len(PALETTE)],
            "marker":    MARKERS[i % len(MARKERS)],
            "linestyle": LINESTYLES[i % len(LINESTYLES)],
        })
        n_epoch = len(df)
        print(f"[OK] {label}  ({n_epoch} epoch)")
    except Exception as e:
        load_errors.append((fpath, e))
        print(f"[SKIP] {fpath.name}: {e}")

if load_errors:
    print(f"\n[WARN] {len(load_errors)} file dilewati karena error.\n")

if not meta_list:
    print("[ERROR] Tidak ada data berhasil dimuat.")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────
# Output 1: Combined CSV (semua epoch, semua eksperimen)
# ─────────────────────────────────────────────────────────────

combined_df = pd.concat(all_records, ignore_index=True)
combined_csv = OUTPUT_DIR / "trainlog_comparison_all.csv"
combined_df.to_csv(combined_csv, index=False, float_format="%.6f")
print(f"\n[Saved] Combined CSV -> {combined_csv}")
print(f"         Total baris  : {len(combined_df)}")


# ─────────────────────────────────────────────────────────────
# Output 2: Best-epoch summary CSV
# ─────────────────────────────────────────────────────────────

def best_row(meta: dict) -> dict:
    df  = meta["df"]
    idx = df["val_f1"].idxmax()
    row = df.loc[idx]
    return {
        "experiment":   meta["label"],
        "source_file":  df["source_file"].iloc[0],
        "total_epochs": int(df["epoch"].max()),
        "best_epoch":   int(row["epoch"]),
        "train_loss_at_best": round(float(row["train_loss"]), 6),
        "val_f1_best":        round(float(row["val_f1"]),     6),
        "val_accuracy_best":  round(float(row["val_accuracy"]), 6)
                              if not pd.isna(row["val_accuracy"]) else None,
        "val_f1_last_epoch":  round(float(df.loc[df["epoch"].idxmax(), "val_f1"]), 6),
    }

summary_rows = [best_row(m) for m in meta_list]
summary_df = pd.DataFrame(summary_rows)
summary_csv = OUTPUT_DIR / "trainlog_best_summary.csv"
summary_df.to_csv(summary_csv, index=False, float_format="%.6f")

print(f"\n[Saved] Best summary -> {summary_csv}")
print()
print("=" * 80)
print("  RINGKASAN BEST EPOCH (by val_f1)")
print("=" * 80)
print(
    summary_df[["experiment", "total_epochs", "best_epoch",
                "val_f1_best", "val_accuracy_best", "train_loss_at_best"]]
    .to_string(index=False)
)
print("=" * 80)


# ─────────────────────────────────────────────────────────────
# Output 3: Plot
# ─────────────────────────────────────────────────────────────

plt.style.use("seaborn-v0_8-whitegrid")

fig = plt.figure(figsize=(18, 13))
fig.suptitle(
    "Training Log Comparison — KBLI Classification Experiments",
    fontsize=14, fontweight="bold", y=0.98,
)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.32)
ax_loss   = fig.add_subplot(gs[0, :2])   # Train Loss  (wide)
ax_valf1  = fig.add_subplot(gs[1, 0])    # Val F1
ax_valacc = fig.add_subplot(gs[1, 1])    # Val Accuracy
ax_table  = fig.add_subplot(gs[:, 2])    # Summary table (tall)


def _plot_metric(ax, col: str, ylabel: str, title: str, annotate: bool = False):
    for m in meta_list:
        df = m["df"]
        if df[col].isna().all():
            continue
        ax.plot(
            df["epoch"], df[col],
            label=m["label"],
            color=m["color"],
            linestyle=m["linestyle"],
            marker=m["marker"],
            markersize=5,
            linewidth=1.8,
        )
        if annotate:
            best_idx = df[col].idxmax()
            bx = df.loc[best_idx, "epoch"]
            by = df.loc[best_idx, col]
            ax.annotate(
                f"{by:.3f}",
                xy=(bx, by),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                color=m["color"],
                fontweight="bold",
            )
    ax.set_xlabel("Epoch", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(fontsize=7, loc="best", framealpha=0.7)
    ax.tick_params(labelsize=8)


_plot_metric(ax_loss,   "train_loss",   "Loss",     "Train Loss per Epoch")
_plot_metric(ax_valf1,  "val_f1",       "F1-macro", "Validation F1-macro per Epoch",  annotate=True)
_plot_metric(ax_valacc, "val_accuracy", "Accuracy", "Validation Accuracy per Epoch",  annotate=True)


# ── Tabel ringkasan di kolom kanan ──
ax_table.axis("off")

col_labels = ["Experiment", "Total\nEpoch", "Best\nEpoch",
              "Val F1\n(best)", "Val Acc\n(best)"]
table_data = []
for m in meta_list:
    br = best_row(m)
    # potong label panjang
    short_label = m["label"].split(" | ")[-1].replace("baseline_", "").replace("_train_log", "")
    table_data.append([
        short_label,
        str(br["total_epochs"]),
        str(br["best_epoch"]),
        f"{br['val_f1_best']:.4f}",
        f"{br['val_accuracy_best']:.4f}" if br["val_accuracy_best"] is not None else "—",
    ])

tbl = ax_table.table(
    cellText=table_data,
    colLabels=col_labels,
    cellLoc="center",
    loc="center",
    bbox=[0, 0.05, 1, 0.88],
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(8)

for j in range(len(col_labels)):
    tbl[0, j].set_facecolor("#2C3E50")
    tbl[0, j].set_text_props(color="white", fontweight="bold")

for i in range(1, len(table_data) + 1):
    bg = "#ECF0F1" if i % 2 == 0 else "#FFFFFF"
    exp_color = meta_list[i - 1]["color"]
    for j in range(len(col_labels)):
        tbl[i, j].set_facecolor(bg)
    tbl[i, 0].set_facecolor(exp_color + "44")

ax_table.set_title("Best Epoch Summary", fontsize=11, fontweight="bold", pad=10)

# ── simpan ──
out_png = OUTPUT_DIR / "trainlog_comparison.png"
fig.savefig(out_png, dpi=150, bbox_inches="tight")
print(f"\n[Saved] Plot -> {out_png}")

plt.show()
print("\n[Done] Selesai.")
