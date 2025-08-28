
import pandas as pd

tone_path = "/Users/jiaweixu/Desktop/project/tagging_images/tone_tags.csv"
meta_path = "/Users/jiaweixu/Desktop/project/isic_to_tag_fst_stratified_3000.csv"
out_path  = "/Users/jiaweixu/Desktop/project/metadata_with_tone.csv"

df_tone = pd.read_csv(tone_path)
df_meta = pd.read_csv(meta_path)

# outer join on isic_id
df = pd.merge(df_meta, df_tone, on="isic_id", how="left")

# keep only definitive labels
df = df[df["tone_label"].isin(["Light", "Dark"])]

# save merged metadata
df.to_csv(out_path, index=False)
print(f"✔ Saved to {out_path}")

# cross-tab: diagnosis × tone
tbl = (
    df.groupby(["diagnosis_1", "tone_label"])
      .size()
      .unstack(fill_value=0)
      .rename_axis(None, axis=1)
)

print("\nCounts by diagnosis × tone:")
print(tbl)
