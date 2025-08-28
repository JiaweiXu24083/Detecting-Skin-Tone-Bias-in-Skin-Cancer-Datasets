import pandas as pd

def split_and_save(csv_path, prefix, train_frac=0.7, val_frac=0.15, test_frac=0.15):
    df = pd.read_csv(csv_path)
    df['diagnosis_label'] = df['diagnosis_1'].map({'Benign': 'Benign', 'Malignant': 'Malignant'})
    df['tone_label'] = df['tone_label'].str.capitalize()

    dfs_train, dfs_val, dfs_test = [], [], []

    for (tone, label), group in df.groupby(['tone_label', 'diagnosis_label']):
        n = len(group)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)
        n_test = n - n_train - n_val

        shuffled = group.sample(frac=1, random_state=42).reset_index(drop=True)
        dfs_train.append(shuffled.iloc[:n_train])
        dfs_val.append(shuffled.iloc[n_train:n_train+n_val])
        dfs_test.append(shuffled.iloc[n_train+n_val:])

        print(f"{prefix}: {tone}-{label}: train={n_train}, val={n_val}, test={n_test}")

    train_df = pd.concat(dfs_train).sample(frac=1, random_state=42).reset_index(drop=True)
    val_df = pd.concat(dfs_val).sample(frac=1, random_state=42).reset_index(drop=True)
    test_df = pd.concat(dfs_test).sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"\n----- {prefix} Split Done -----")
    print(f"Train samples: {len(train_df)}")
    print(f"Val samples: {len(val_df)}")
    print(f"Test samples: {len(test_df)}")

    train_df.to_csv(f"/Users/jiaweixu/Desktop/project/train_{prefix}.csv", index=False)
    val_df.to_csv(f"/Users/jiaweixu/Desktop/project/val_{prefix}.csv", index=False)
    test_df.to_csv(f"/Users/jiaweixu/Desktop/project/test_{prefix}.csv", index=False)

balanced_csv = "/Users/jiaweixu/Desktop/project/balanced_metadata_2025-07-20.csv"
imbalanced_csv = "/Users/jiaweixu/Desktop/project/metadata_with_latest.csv"


split_and_save(balanced_csv, "balanced")
split_and_save(imbalanced_csv, "imbalanced")
