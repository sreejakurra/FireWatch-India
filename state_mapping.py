
import pandas as pd
import geopandas as gpd
from pathlib import Path

# File locations
input_file = Path("data/processed/fire_data_cleaned.csv")
geojson_file = Path("data/india_states.geojson")
output_file = Path("data/processed/fire_data_with_states.csv")

print("Loading Indian state boundaries...")
states = gpd.read_file(geojson_file)

# Find the column containing state names
possible_columns = [
    "shapeName", "NAME_1", "name", "NAME",
    "State", "state", "state_name"
]

state_column = next(
    (col for col in possible_columns if col in states.columns),
    None
)

if state_column is None:
    print("Available GeoJSON columns:", list(states.columns))
    raise ValueError("Could not identify the state-name column.")

print("Using state column:", state_column)

# Ensure boundaries use latitude/longitude coordinates
if states.crs is None:
    states = states.set_crs("EPSG:4326")
else:
    states = states.to_crs("EPSG:4326")

states = states[[state_column, "geometry"]].copy()
states = states.rename(columns={state_column: "state"})

# Process the large dataset in smaller chunks
chunk_size = 100000
first_chunk = True
total_rows = 0

print("Mapping fire detections to states...")

for chunk in pd.read_csv(input_file, chunksize=chunk_size):

    points = gpd.GeoDataFrame(
        chunk.copy(),
        geometry=gpd.points_from_xy(
            chunk["longitude"],
            chunk["latitude"]
        ),
        crs="EPSG:4326"
    )

    result = gpd.sjoin(
        points,
        states,
        how="left",
        predicate="within"
    )

    result = result.drop(columns=["geometry", "index_right"],
                         errors="ignore")

    result["state"] = result["state"].fillna("Unknown")

    result.to_csv(
        output_file,
        index=False,
        mode="w" if first_chunk else "a",
        header=first_chunk
    )

    first_chunk = False
    total_rows += len(chunk)

    print(f"Processed {total_rows:,} records")

print("\nSTATE MAPPING COMPLETED!")
print("Total records:", f"{total_rows:,}")
print("Final file:", output_file)
