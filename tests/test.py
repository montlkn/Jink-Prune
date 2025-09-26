import pandas as pd

# Load your processed CSV
df = pd.read_csv('data/processed/walk_optimized_landmarks.csv')

# Find Empire State
empire_mask = df['build_nme'].str.contains('Empire State', case=False, na=False)
if empire_mask.any():
    empire = df[empire_mask].iloc[0]
    print(f"Empire State: {empire['build_nme']}")
    print(f"Score: {empire['final_score']}")
    print(f"Rank: {df['final_score'].rank(ascending=False)[empire.name]}")
else:
    print("Empire State not found")

# Show what's scoring higher
top_10 = df.nlargest(10, 'final_score')
print("\nTop 10:")
for i, (_, building) in enumerate(top_10.iterrows(), 1):
    print(f"{i}. {building['build_nme']} - {building['final_score']:.1f}")