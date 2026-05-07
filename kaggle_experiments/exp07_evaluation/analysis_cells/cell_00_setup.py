## CELL 00 — Setup & Load Data
## Copy-paste cell ini sebagai cell pertama di notebook

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix
)

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("Set2")
pd.set_option('display.max_colwidth', 200)
pd.set_option('display.float_format', '{:.4f}'.format)

# ── Paths ──────────────────────────────────────────────────────────────
BASE = '../../result'
path_tfidf      = f'{BASE}/exp-03/baseline_tfidf_predictions.csv'
path_indobert   = f'{BASE}/exp-03/baseline_std_predictions.csv'
path_coteaching = f'{BASE}/exp-04/coteaching_han_predictions.csv'
path_codebook   = '../../data/kbli_codebook_final.csv'

# ── Load predictions ───────────────────────────────────────────────────
df_tfidf      = pd.read_csv(path_tfidf)
df_indobert   = pd.read_csv(path_indobert)
df_coteaching = pd.read_csv(path_coteaching)

# ── Unified DataFrame ──────────────────────────────────────────────────
df = pd.DataFrame({
    'text_joined'     : df_tfidf['text_joined'],
    'true_lv5'        : df_tfidf['kbli_level5'].astype(str).str.zfill(5),
    'pred_tfidf'      : df_tfidf['predicted_kode'].astype(str).str.zfill(5),
    'pred_indobert'   : df_indobert['predicted_kode'].astype(str).str.zfill(5),
    'pred_coteaching' : df_coteaching['predicted_kode'].astype(str).str.zfill(5),
})

# ── Codebook ───────────────────────────────────────────────────────────
codebook = pd.read_csv(path_codebook, dtype={'code_lv5': str})
codebook['code_lv5'] = codebook['code_lv5'].str.zfill(5)

lv5_to_desc  = dict(zip(codebook['code_lv5'], codebook['title_lv5']))
lv5_to_lv1   = dict(zip(codebook['code_lv5'], codebook['code_lv1'].astype(str)))

# code_lv2/lv3/lv4 tidak ada di codebook → derive dari 2/3/4 digit pertama code_lv5
lv5_to_lv2   = {c: c[:2] for c in codebook['code_lv5']}
lv5_to_lv3   = {c: c[:3] for c in codebook['code_lv5']}
lv5_to_lv4   = {c: c[:4] for c in codebook['code_lv5']}
lv5_to_lv1desc = dict(zip(codebook['code_lv5'], codebook['title_lv1']))

# Enrich df with hierarchy
for col in ['true', 'tfidf', 'indobert', 'coteaching']:
    src = 'true_lv5' if col == 'true' else f'pred_{col}'
    df[f'{col}_lv1'] = df[src].map(lv5_to_lv1)
    df[f'{col}_lv2'] = df[src].map(lv5_to_lv2)
    df[f'{col}_lv3'] = df[src].map(lv5_to_lv3)
    df[f'{col}_lv4'] = df[src].map(lv5_to_lv4)

df['true_desc'] = df['true_lv5'].map(lv5_to_desc)

# ── Correctness flags ──────────────────────────────────────────────────
df['tfidf_correct']      = df['true_lv5'] == df['pred_tfidf']
df['indobert_correct']   = df['true_lv5'] == df['pred_indobert']
df['coteaching_correct'] = df['true_lv5'] == df['pred_coteaching']

# ── Result JSONs ───────────────────────────────────────────────────────
with open(f'{BASE}/exp-03/baseline_std_results.json') as f:
    res03 = json.load(f)
with open(f'{BASE}/exp-04/coteaching_han_results.json') as f:
    res04 = json.load(f)

print(f"Total samples : {len(df):,}")
print(f"Total classes : {df['true_lv5'].nunique()}")
print(f"\nData loaded successfully!")
