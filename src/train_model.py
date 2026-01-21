import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

def main():
    # Build path to feature data
    current_file_path = Path(__file__).resolve()
    data_path = current_file_path.parent.parent / "data" / "ride_features.csv"

    # Load features
    df = pd.read_csv(data_path)

    # Separate features and target
    X = df.drop("cancelled", axis=1)
    y = df["cancelled"]

    # Define column types
    numeric_features = ["distance_km", "price"]
    categorical_features = ["city"]

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
        ]
    )

    # ML pipeline
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluation
    print("Model evaluation report:")
    print(classification_report(y_test, y_pred))

if __name__ == "__main__":
    main()
