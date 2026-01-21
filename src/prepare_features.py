import pandas as pd
from pathlib import Path

def main():
    # Build path to raw data
    current_file_path = Path(__file__).resolve()
    data_path = current_file_path.parent.parent / "data" / "ride_requests.csv"

    # Read raw data
    df = pd.read_csv(data_path)

    # Select features for ML
    features_df = df[[
        "distance_km",
        "price",
        "city",
        "cancelled"
    ]]

    # Save features
    output_path = current_file_path.parent.parent / "data" / "ride_features.csv"
    features_df.to_csv(output_path, index=False)

    print("Feature dataset created successfully ✅")
    print(features_df.head())

if __name__ == "__main__":
    main()
