
import pandas as pd
import os

# -----------------------------------
# 1. FILE PATHS
# -----------------------------------

INPUT_FILE = "data/raw/fire_archive_SV-C2_860656.csv"
OUTPUT_FOLDER = "data/processed"
OUTPUT_FILE = os.path.join(OUTPUT_FOLDER, "fire_data_cleaned.csv")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# -----------------------------------
# 2. LOAD DATASET
# -----------------------------------

print("Loading NASA FIRMS dataset...")

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("Original dataset shape:", df.shape)

# -----------------------------------
# 3. CLEAN COLUMN NAMES
# -----------------------------------

df.columns = df.columns.str.strip().str.lower()

# -----------------------------------
# 4. REMOVE DUPLICATES
# -----------------------------------

duplicates = df.duplicated().sum()
df = df.drop_duplicates()

print("Duplicates removed:", duplicates)

# -----------------------------------
# 5. CONVERT NUMERIC COLUMNS
# -----------------------------------

numeric_columns = [
    "latitude",
    "longitude",
    "brightness",
    "scan",
    "track",
    "acq_time",
    "bright_t31",
    "frp"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# -----------------------------------
# 6. HANDLE INVALID COORDINATES
# -----------------------------------

before = len(df)

df = df.dropna(subset=["latitude", "longitude"])

df = df[
    df["latitude"].between(-90, 90) &
    df["longitude"].between(-180, 180)
].copy()

print("Invalid coordinate records removed:", before - len(df))

# -----------------------------------
# 7. CONVERT DATE AND TIME
# -----------------------------------

df["acq_date"] = pd.to_datetime(
    df["acq_date"],
    errors="coerce"
)

df["acq_time"] = pd.to_numeric(
    df["acq_time"],
    errors="coerce"
)

time_text = df["acq_time"].astype("Int64").astype("string").str.zfill(4)

date_text = df["acq_date"].dt.strftime("%Y-%m-%d")

df["acq_datetime"] = pd.to_datetime(
    date_text + " " + time_text,
    format="%Y-%m-%d %H%M",
    errors="coerce",
    utc=True
)

# -----------------------------------
# 8. CREATE TIME FEATURES
# -----------------------------------

df["year"] = df["acq_date"].dt.year
df["month"] = df["acq_date"].dt.month
df["day"] = df["acq_date"].dt.day

def get_season(month):
    if pd.isna(month):
        return "Unknown"
    month = int(month)

    if month in [3, 4, 5]:
        return "Summer"
    elif month in [6, 7, 8, 9]:
        return "Monsoon"
    elif month in [10, 11]:
        return "Post-Monsoon"
    else:
        return "Winter"

df["season"] = df["month"].apply(get_season)

# -----------------------------------
# 9. STANDARDIZE TEXT COLUMNS
# -----------------------------------

for column in ["satellite", "instrument", "confidence",
               "version", "daynight", "type"]:
    df[column] = df[column].astype("string").str.strip()

# -----------------------------------
# 10. SAVE CLEANED DATASET
# -----------------------------------

df.to_csv(OUTPUT_FILE, index=False)

# -----------------------------------
# 11. FINAL REPORT
# -----------------------------------

print("\n========== PREPROCESSING REPORT ==========")

print("Final dataset shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nConfidence distribution:")
print(df["confidence"].value_counts(dropna=False))

print("\nFire detections by year:")
print(df["year"].value_counts().sort_index())

print("\nFire detections by season:")
print(df["season"].value_counts())

print("\nCleaned dataset saved successfully!")
print("Location:", OUTPUT_FILE)

print("\n==========================================")