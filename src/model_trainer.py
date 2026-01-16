import joblib
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

class ModelTrainer:
    def __init__(self):
        self.model = LinearRegression()
        
    def train(self, X_train, y_train):
        """Trains the Linear Regression model."""
        self.model.fit(X_train, y_train)
        
    def evaluate(self, X_test, y_test):
        """Evaluates model and returns metrics."""
        y_pred = self.model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        return {
            "mse": mse,
            "r2": r2
        }
        
    def save(self, filepath):
        """Saves the trained model."""
        joblib.dump(self.model, filepath)
        print(f"Model saved to {filepath}")
        
    def load(self, filepath):
        """Loads a trained model."""
        self.model = joblib.load(filepath)
