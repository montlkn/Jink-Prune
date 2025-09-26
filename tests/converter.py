import pandas as pd
import geopandas as gpd
import shapely.wkt as wkt

# Define the input CSV and the desired output GeoJSON path
csv_path = 'data/processed/walk_optimized_landmarks.csv'
geojson_path = 'data/processed/walk_optimized_landmarks.geojson'

print(f"Reading final data from: {csv_path}")
# Step 1: Read the CSV file that was successfully created
df = pd.read_csv(csv_path)

print("Parsing geometry from text...")
# Step 2: Convert the 'geometry' column from text back into real geometry objects
df['geometry'] = df['geometry'].apply(wkt.loads)

print("Creating GeoDataFrame...")
# Step 3: Create the GeoDataFrame, making sure to set the correct CRS
# Your project uses EPSG:2263 for processing.
gdf = gpd.GeoDataFrame(df, geometry='geometry', crs="EPSG:2263")

print(f"Saving final output to: {geojson_path}")
# Step 4: Save the result to a GeoJSON file
gdf.to_file(geojson_path, driver='GeoJSON')

print("Success! GeoJSON file created.")