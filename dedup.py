import pandas as pd

df = pd.read_csv("E:\jink_pruner\data\processed\walk_optimized_landmarks.csv")

# Replace 0s with address for better identity
df["build_nme"] = df["build_nme"].replace("0", pd.NA)
df["build_nme"] = df["build_nme"].fillna(df["des_addres"])

# Normalize carefully
df["build_nme_clean"] = (
    df["build_nme"]
    .str.lower()
    .str.replace(r"[^a-z0-9\s]", "", regex=True)
    .str.strip()
)

# Group by name + borough + type to retain more variation
df_soft = (
    df.sort_values("final_score", ascending=False)
      .drop_duplicates(subset=["build_nme_clean", "Borough", "build_type"])
      .drop(columns=["build_nme_clean"])
)

print("Original:", len(df), "→ Soft deduped:", len(df_soft))
df_soft.to_csv("walk_optimized_landmarks_soft_deduped.csv", index=False)
