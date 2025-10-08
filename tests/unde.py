import pandas as pd
df = pd.read_csv("E:/jink_pruner/data/raw/Individual_Landmark_and_Historic_District_Building_Database_20250918.csv")
print(f"'not determined' architects: {(df['Arch_Build'] == 'not determined').sum()}")
exit()