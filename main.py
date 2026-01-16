import argparse
import os
import sys
from src.data_loader import load_data
from src.preprocessor import DataPreprocessor
from src.model_trainer import ModelTrainer
from src.predictor import Predictor

DATA_PATH = os.path.join("data", "student_performance.csv")
MODEL_PATH = os.path.join("models", "linear_regression.pkl")
PREPROCESSOR_PATH = os.path.join("models", "preprocessor.pkl")

def train():
    print("Starting training pipeline...")
    
    # 1. Load Data
    df = load_data(DATA_PATH)
    
    # 2. Preprocess
    print("Preprocessing data...")
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.prepare_data(df)
    
    # Fit and transform training data
    X_train_processed = preprocessor.fit_transform(X_train)
    # Transform test data
    X_test_processed = preprocessor.transform(X_test)
    
    # Save preprocessor
    os.makedirs("models", exist_ok=True)
    preprocessor.save(PREPROCESSOR_PATH)
    print(f"Preprocessor saved to {PREPROCESSOR_PATH}")
    
    # 3. Train Model
    print("Training model...")
    trainer = ModelTrainer()
    trainer.train(X_train_processed, y_train)
    
    # 4. Evaluate
    metrics = trainer.evaluate(X_test_processed, y_test)
    print(f"Model Evaluation: MSE={metrics['mse']:.2f}, R2={metrics['r2']:.2f}")
    
    # 5. Save Model
    trainer.save(MODEL_PATH)

def predict(args):
    print("Running prediction...")
    if not os.path.exists(MODEL_PATH) or not os.path.exists(PREPROCESSOR_PATH):
        print("Model or preprocessor not found. Please run 'train' first.")
        return

    predictor = Predictor(MODEL_PATH, PREPROCESSOR_PATH)
    
    input_data = {
        'Hours Studies': args.hours,
        'Previous Scores': args.scores,
        'Extracurricular Activities': args.activities,
        'Sleep Hours': args.sleep,
        'Sample Question Papers Practiced': args.papers
    }
    
    result = predictor.predict(input_data)
    print(f"Predicted Performance Index: {result:.2f}")

def main():
    parser = argparse.ArgumentParser(description="Student Performance Prediction System")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Train command
    subparsers.add_parser("train", help="Train the model")
    
    # Predict command
    predict_parser = subparsers.add_parser("predict", help="Predict performance")
    predict_parser.add_argument("--hours", type=float, required=True, help="Hours Studies")
    predict_parser.add_argument("--scores", type=float, required=True, help="Previous Scores")
    predict_parser.add_argument("--activities", type=str, required=True, choices=['Yes', 'No'], help="Extracurricular Activities (Yes/No)")
    predict_parser.add_argument("--sleep", type=float, required=True, help="Sleep Hours")
    predict_parser.add_argument("--papers", type=int, required=True, help="Sample Question Papers Practiced")
    
    args = parser.parse_args()
    
    if args.command == "train":
        train()
    elif args.command == "predict":
        predict(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
