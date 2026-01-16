import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
import joblib

class DataPreprocessor:
    def __init__(self):
        self.pipeline = None
        self.numerical_features = ['Hours Studies', 'Previous Scores', 'Sleep Hours', 'Sample Question Papers Practiced']
        self.categorical_features = ['Extracurricular Activities']
        
    def fit_transform(self, X, y=None):
        """Fits the preprocessor and transforms the data."""
        
        # Define transformers
        numeric_transformer = StandardScaler()
        categorical_transformer = OneHotEncoder(handle_unknown='ignore')
        
        self.pipeline = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, self.numerical_features),
                ('cat', categorical_transformer, self.categorical_features)
            ]
        )
        
        return self.pipeline.fit_transform(X)
    
    def transform(self, X):
        """Transforms new data using the fitted pipeline."""
        if self.pipeline is None:
            raise ValueError("Preprocessor has not been fitted yet.")
        return self.pipeline.transform(X)
    
    def save(self, filepath):
        """Saves the fitted pipeline object."""
        joblib.dump(self.pipeline, filepath)
        
    def load(self, filepath):
        """Loads a pre-fitted pipeline object."""
        self.pipeline = joblib.load(filepath)

    @staticmethod
    def prepare_data(df, target_column='Performance Index', test_size=0.2, random_state=42):
        """Splits data into features (X) and target (y), then train-test split."""
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
        return X_train, X_test, y_train, y_test
