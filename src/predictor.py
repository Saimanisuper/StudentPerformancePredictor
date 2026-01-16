import pandas as pd
import joblib
import os
from src.preprocessor import DataPreprocessor

class Predictor:
    def __init__(self, model_path, preprocessor_path):
        self.model = joblib.load(model_path)
        # We need to load the fitted pipeline from the preprocessor file
        # Note: In a real scenario, we'd probably use a combined pipeline, 
        # but decoupling them as per requirement is fine.
        # However, DataPreprocessor class has a load method.
        self.preprocessor = DataPreprocessor()
        self.preprocessor.load(preprocessor_path)
        
    def predict(self, input_data):
        """
        Predicts performance based on input dictionary.
        Args:
            input_data (dict): Dictionary containing feature values.
        Returns:
            float: Predicted Performance Index
        """
        # Convert dict to DataFrame
        df = pd.DataFrame([input_data])
        
        # Preprocess
        X_transformed = self.preprocessor.transform(df)
        
        # Predict
        prediction = self.model.predict(X_transformed)
        return prediction[0]
