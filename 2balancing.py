import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("/Users/jiaweixu/Desktop/project/isic_final_fst_I_VI_unique.csv")

# tone mapping 
df["tone_label"] = df["fitzpatrick_skin_type"].apply(
    lambda t: "light" if t in ["I", "II"] else "dark"
)

# down-sample to strict balance (tone × diagnosis) 
orig_counts = df.groupby(["tone_label", "diagnosis_1"]).size().unstack(fill_value=0)
min_malignant = orig_counts.loc[:, "Malignant"].min()

samples = []
for tone in ["light", "dark"]:
    # equal malignant
    m_sub = df[(df["tone_label"] == tone) & (df["diagnosis_1"] == "Malignant")]
    samples.append(m_sub.sample(n=min_malignant, random_state=42))
    # equal benign
    b_sub = df[(df["tone_label"] == tone) & (df["diagnosis_1"] == "Benign")]
    samples.append(b_sub.sample(n=min_malignant, random_state=42))

df_balanced = pd.concat(samples).reset_index(drop=True)

out_csv = "/Users/jiaweixu/Desktop/project/isic_final_fst_I_VI_balanced.csv"
df_balanced.to_csv(out_csv, index=False)

print("Original:\n", orig_counts)
print("\nBalanced:\n", df_balanced.groupby(["tone_label", "diagnosis_1"]).size().unstack())

# pie chart 
combo = (
    df_balanced.groupby(["tone_label", "diagnosis_1"])
    .size()
    .reset_index(name="count")
)
combo["label"] = combo["tone_label"].str.capitalize() + "-" + combo["diagnosis_1"].str.capitalize()

def pct_fmt(vals):
    total = sum(vals)
    return lambda p: f"{p:.1f}% ({int(round(p * total / 100))})"

plt.figure(figsize=(7, 7))
plt.pie(
    combo["count"],
    labels=combo["label"],
    autopct=pct_fmt(combo["count"]),
    colors=plt.cm.tab20.colors,
    startangle=90,
    counterclock=False,
)
plt.title("ISIC Balanced Dataset Distribution (Light/Dark)")
plt.tight_layout()
plt.savefig("/Users/jiaweixu/Desktop/project/isic_fig_balanced_combo_piechart_final.png", dpi=300)
plt.show()
