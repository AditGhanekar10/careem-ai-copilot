import pandas as pd
from pathlib import Path

def main():
    # Build path to data file safely
    current_file_path = Path(__file__).resolve()
    data_path = current_file_path.parent.parent / "data" / "ride_requests.csv"

    # Read data
    df = pd.read_csv(data_path)

    print("First 5 rows of the data:")
    print(df.head())

    # Average price per city
    print("\nAverage ride price per city:")
    avg_price = df.groupby("city")["price"].mean().round(2)
    print(avg_price)

if __name__ == "__main__":
    main()
