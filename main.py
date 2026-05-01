import os
from src.data_generator import generate_synthetic_transactions
from src.train_model import train_and_evaluate

def main():
    data_path = "data/transactions.csv"
    if not os.path.exists(data_path):
        print("Dataset not found. Creating synthetic transaction dataset...")
        generate_synthetic_transactions(n_samples=10000, fraud_ratio=0.035, output_path=data_path)
        print(f"Saved synthetic dataset at {data_path}")
    else:
        print(f"Using existing dataset at {data_path}")

    print("Training and evaluating fraud detection models...")
    summary = train_and_evaluate(data_path)

    print("\nProject run completed successfully!")
    print(f"Best model: {summary['best_model']}")
    print("Check outputs/, images/, and models/ folders.")

if __name__ == "__main__":
    main()
