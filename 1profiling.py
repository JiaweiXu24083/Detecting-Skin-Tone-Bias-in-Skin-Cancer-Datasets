import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

csv_path = "/Users/jiaweixu/Desktop/project/all_isic_metadata.csv"
out_csv = "/Users/jiaweixu/Desktop/project/isic_final_fst_I_VI_unique.csv"
bar_png = "/Users/jiaweixu/Desktop/project/isic_fig_fst_tone_distribution_final.png"
pie_png = "/Users/jiaweixu/Desktop/project/isic_fig_imbalanced_combo_piechart_final.png"

df = pd.read_csv(csv_path)
print(f"Raw rows: {len(df)}")
print("Columns:", df.columns.tolist())

# attempt to locate useful columns automatically
collection_field = next((c for c in df.columns if re.search("collection", c, re.I)), None)
attr_field = next((c for c in df.columns if re.search("attribution", c, re.I)), None)
print("Detected collection field:", collection_field)
print("Detected attribution field:", attr_field)

# keep only required columns
cols = ["isic_id", "diagnosis_1", "fitzpatrick_skin_type"]
if collection_field:
    cols.append(collection_field)
if attr_field:
    cols.append(attr_field)
df = df.loc[:, list(dict.fromkeys(cols))]

# filter rows of interest
valid_fst = ["I", "II", "III", "IV", "V", "VI"]
valid_diag = ["Benign", "Malignant"]
df = (
    df[df["fitzpatrick_skin_type"].isin(valid_fst) & df["diagnosis_1"].isin(valid_diag)]
    .dropna(subset=["fitzpatrick_skin_type", "diagnosis_1"])
)
print(f"After filtering: {len(df)} images")

# deduplicate by id
df = df.drop_duplicates(subset=["isic_id"])
print(f"Unique ids: {len(df)}")

# tone label
def to_tone(fst):
    return "light" if fst in ["I", "II"] else "dark"

df["tone_label"] = df["fitzpatrick_skin_type"].apply(to_tone)

# save filtered metadata
df.to_csv(out_csv, index=False)
print("Saved:", out_csv)

# collection stats
if collection_field:
    flat = [
        item.strip()
        for sub in df[collection_field].dropna().astype(str).str.split(";|,")
        for item in sub
        if item.strip()
    ]
    print("\nTop collections:")
    for k, v in Counter(flat).most_common(10):
        print(f"{k}: {v}")

# benign/malignant by FST
print("\nBenign/Malignant per FST:")
fst_dist = df.groupby(["fitzpatrick_skin_type", "diagnosis_1"]).size().unstack().fillna(0)
print(fst_dist)

# stacked bar
fst_labels = valid_fst
benign = fst_dist["Benign"].reindex(fst_labels, fill_value=0)
malig = fst_dist["Malignant"].reindex(fst_labels, fill_value=0)
plt.figure(figsize=(8, 5))
plt.bar(fst_labels, benign, label="Benign", color="#9c9c9c")
plt.bar(fst_labels, malig, bottom=benign, label="Malignant", color="#d3d3d3")

for i, (b, m) in enumerate(zip(benign, malig)):
    plt.text(i, b / 2, int(b), ha="center", va="center", fontsize=10, color="#222")
    if m > 0:
        plt.text(i, b + m / 2, int(m), ha="center", va="center", fontsize=10, color="#444")

plt.xticks(range(len(fst_labels)), [f"FST {x}" for x in fst_labels], fontsize=12)
plt.ylabel("Image Count")
plt.title("Fitzpatrick Skin Type Distribution", fontsize=15)
ymax = (benign + malig).max()
plt.text(0.75, ymax + 180, "Light Skin Tone", ha="center", va="bottom", fontsize=13)
plt.text(3.5, ymax + 180, "Dark Skin Tone", ha="center", va="bottom", fontsize=13)
plt.axvline(x=1.5, color='black', linestyle='--', linewidth=2)
plt.legend(fontsize=12, frameon=False)
plt.ylim(0, ymax + 350)
plt.tight_layout()
plt.savefig(bar_png, dpi=300)
plt.show()

# light/dark x benign/malignant pie
combo_counts = (
    df.groupby(["tone_label", "diagnosis_1"]).size().reset_index(name="count")
)
combo_counts["label"] = (
    combo_counts["tone_label"].str.capitalize()
    + "-"
    + combo_counts["diagnosis_1"].str.capitalize()
)
labels = combo_counts["label"]
counts = combo_counts["count"]
def pct(values):
    def inner(pct):
        total = sum(values)
        return f"{pct:.1f}% ({int(round(pct * total / 100.0))})"
    return inner

plt.figure(figsize=(7, 7))
plt.pie(
    counts,
    labels=labels,
    autopct=pct(counts),
    colors=plt.cm.tab20.colors,
    startangle=90,
    counterclock=False,
)
plt.title("ISIC Imbalanced Dataset Distribution (Light/Dark)", fontsize=14)
plt.tight_layout()
plt.savefig(pie_png, dpi=300)
plt.show()

# attribution stats
if attr_field:
    print("\nTop attributions:")
    print(df[attr_field].value_counts().head(10))
