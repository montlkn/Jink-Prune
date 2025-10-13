import pandas as pd

# Load your landmarks CSV
df = pd.read_csv("data/raw/Individual_Landmark_and_Historic_District_Building_Database_20250918.csv")

# Try to detect the right column automatically (just in case)
type_col = "Build_Type"

counts = df[type_col].value_counts(dropna=False)

# Write to text file
output_path = "outputs/building_type_counts.txt"
counts.to_csv(output_path, sep="\t", header=["count"])

print(f"✅ Wrote {len(counts)} type counts to {output_path}")
print("Top 10 preview:")
print(counts.head(50))
