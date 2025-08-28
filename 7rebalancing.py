
"""
Merge newly tagged tone labels into the original metadata, regenerate
imbalanced and balanced CSVs, and plot updated distributions.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import date

old_meta = "/Users/jiaweixu/Desktop/project/isic_final_fst_I_VI_unique.csv"
new_tone = "/Users/jiaweixu/Desktop/project/metadata_with_tone.csv"
save_imb = "/Users/jiaweixu/Desktop/project/metadata_with_latest.csv"
save_bal = f"/Users/jiaweixu/Desktop/project/balanced_metadata_{date.today()}.csv"

np.random.seed(42)

df_old = pd.read_csv(old_meta, dtype={'isic_id': str})

# normalise tone label capitalisation
df_old['tone_label'] = (
    df_old['tone_label'].astype(str).str.strip().str.capitalize()
)

# fill missing tone labels from Fitzpatrick type
fst2tone = {1: 'Light', 2: 'Light', 3: 'Dark', 4: 'Dark', 5: 'Dark', 6: 'Dark'}
need_fill = ~df_old['tone_label'].isin(['Light', 'Dark'])
df_old.loc[need_fill, 'tone_label'] = (
    df_old.loc[need_fill, 'fitzpatrick_skin_type'].map(fst2tone)
)

# read new tone tags 
df_new = (
    pd.read_csv(new_tone, dtype={'isic_id': str})
      .assign(tone_label=lambda d: d['tone_label'].str.capitalize())
)
df_new = df_new[df_new['tone_label'].isin(['Light', 'Dark'])]

# merge (new tags override old) 
df_all = pd.concat([df_old, df_new], ignore_index=True, sort=False)
df_all['from_new'] = df_all.index.isin(df_new.index)

merged = (
    df_all
      .sort_values(['isic_id', 'from_new'])      # keep last (new) row
      .drop_duplicates('isic_id', keep='last')
      .drop(columns='from_new')
      .dropna(subset=['tone_label'])
)

merged.to_csv(save_imb, index=False)
print(f"Saved imbalanced set: {save_imb} (rows={len(merged)})")

# imbalanced pie chart 
combo_imb = (
    merged.groupby(['tone_label', 'diagnosis_1'])
          .size()
          .reset_index(name='count')
)
combo_imb['combo'] = (
    combo_imb['tone_label'].str.capitalize() + '-' +
    combo_imb['diagnosis_1'].str.capitalize()
)

plt.figure(figsize=(7, 7))
plt.pie(
    combo_imb['count'],
    labels=combo_imb['combo'],
    autopct=lambda p: f'{p:.1f}% ({int(p/100.*combo_imb["count"].sum())})',
    colors=plt.cm.tab20.colors,
    startangle=90,
    counterclock=False
)
plt.title("Imbalanced Dataset Distribution (Light/Dark)", fontsize=14)
plt.tight_layout()
plt.savefig("/Users/jiaweixu/Desktop/project/isic_fig_imbalanced_combo_piechart_final.png", dpi=300)
plt.show()

# counts and minimum per subgroup 
counts = merged.groupby(['diagnosis_1', 'tone_label']).size()
print("\nCounts after merge:\n", counts)

n_min = counts.min()
print(f"Minimum subgroup size = {n_min}")

# build balanced set 
balanced = (
    merged.groupby(['diagnosis_1', 'tone_label'], group_keys=False)
          .apply(lambda g: g.sample(n_min, random_state=42))
          .sample(frac=1, random_state=42)
)
balanced.to_csv(save_bal, index=False)
print(f"Saved balanced set: {save_bal} (rows={len(balanced)})")
print("\nBalanced counts:\n",
      balanced.groupby(['diagnosis_1', 'tone_label']).size())

# balanced pie chart 
combo_bal = (
    balanced.groupby(['tone_label', 'diagnosis_1'])
            .size()
            .reset_index(name='count')
)
combo_bal['combo'] = (
    combo_bal['tone_label'].str.capitalize() + '-' +
    combo_bal['diagnosis_1'].str.capitalize()
)

plt.figure(figsize=(7, 7))
plt.pie(
    combo_bal['count'],
    labels=combo_bal['combo'],
    autopct=lambda p: f'{p:.1f}% ({int(p/100.*combo_bal["count"].sum())})',
    colors=plt.cm.tab20.colors,
    startangle=90,
    counterclock=False
)
plt.title("Balanced Dataset Distribution (Light/Dark)", fontsize=14)
plt.tight_layout()
plt.savefig("/Users/jiaweixu/Desktop/project/isic_fig_balanced_combo_piechart_final.png", dpi=300)
plt.show()
