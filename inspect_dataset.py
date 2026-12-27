
import os
import json
import pandas as pd

DATA_DIR = "data"

print("=" * 50)
print("TWIGGY GENIE DATASET INSPECTION")
print("=" * 50)

for filename in os.listdir(DATA_DIR):

    path = os.path.join(DATA_DIR, filename)

    print(f"\nFILE: {filename}")

    if filename.endswith(".csv"):

        df = pd.read_csv(path)

        print("Rows:", len(df))
        print("Columns:", list(df.columns))
        print("\nFirst 3 records:")
        print(df.head(3).to_string(index=False))

    elif filename.endswith(".json"):

        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        print("Data type:", type(data).__name__)

        if isinstance(data, list):
            print("Total records:", len(data))

            if data:
                print("Available fields:", list(data[0].keys()))
                print("First record:", data[0])

        elif isinstance(data, dict):
            print("Available keys:", list(data.keys()))

            for key, value in data.items():
                if isinstance(value, list):
                    print(f"{key}: {len(value)} records")

    elif filename.endswith(".md"):
        with open(path, "r", encoding="utf-8") as file:
            print(file.read())

print("\nDATASET INSPECTION COMPLETED")
