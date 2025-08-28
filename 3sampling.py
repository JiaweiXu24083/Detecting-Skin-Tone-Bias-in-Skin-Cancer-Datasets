import pandas as pd

df = pd.read_csv("/Users/jiaweixu/Desktop/project/all_isic_metadata.csv")

# keep required columns
cols = ["isic_id", "diagnosis_1", "fitzpatrick_skin_type", "attribution"]
df = df[cols]
df = df[df["diagnosis_1"].isin(["Benign", "Malignant"])]

# rows with missing Fitzpatrick type
df_missing = df[
    df["fitzpatrick_skin_type"].isna()
    | (df["fitzpatrick_skin_type"].astype(str).str.strip() == "")
]

# stratified sample: 1 500 benign + 1 500 malignant
n_each = 1500
s_benign = df_missing[df_missing["diagnosis_1"] == "Benign"].sample(n=n_each, random_state=42)
s_malign = df_missing[df_missing["diagnosis_1"] == "Malignant"].sample(n=n_each, random_state=42)
sampled = pd.concat([s_benign, s_malign], ignore_index=True)

print(sampled["diagnosis_1"].value_counts())

out_csv = "/Users/jiaweixu/Desktop/project/isic_to_tag_fst_stratified_3000.csv"
sampled.to_csv(out_csv, index=False)

id_txt = "/Users/jiaweixu/Desktop/project/isic_to_tag_ids.txt"
sampled["isic_id"].to_csv(id_txt, index=False, header=False)
