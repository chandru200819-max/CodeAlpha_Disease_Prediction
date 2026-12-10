"""
Step 1: Download the Early Stage Diabetes Risk Prediction dataset from UCI
and save a local raw copy inside data/raw/.
"""

# Path helps us build file paths cleanly across Windows, macOS, and Linux
from pathlib import Path

# fetch_ucirepo downloads datasets directly from the UCI Machine Learning Repository
from ucimlrepo import fetch_ucirepo


def main() -> None:
    # 1. Fetch the "Early Stage Diabetes Risk Prediction" dataset (UCI ID: 529)
    print("Downloading Early Stage Diabetes Risk Prediction dataset (UCI ID: 529)...")
    diabetes = fetch_ucirepo(id=529)

    # 2. Combine features and target into a single Pandas DataFrame
    # dataset.data.original contains all input features plus the target column
    df = diabetes.data.original

    # 3. Define the output folder and make sure it exists
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 4. Save the raw dataset as a CSV file without adding an extra index column
    output_path = raw_dir / "diabetes_early_stage.csv"
    df.to_csv(output_path, index=False)
    print(f"Dataset saved successfully to: {output_path}")

    # 5. Print official dataset metadata and variable descriptions from UCI
    print("\n--- UCI Dataset Summary ---")
    print("Name:", diabetes.metadata.get("name"))
    print("Number of instances (rows):", diabetes.metadata.get("num_instances"))
    print("Number of features:", diabetes.metadata.get("num_features"))
    print("Additional info:", diabetes.metadata.get("abstract"))

    print("\n--- Official UCI Variables Table ---")
    print(diabetes.variables.to_string(index=False))


if __name__ == "__main__":
    main()
