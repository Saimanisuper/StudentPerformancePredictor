import pandas as pd
import numpy as np
import os

def generate_synthetic_data(filepath, n_samples=1000):
    """Generates a synthetic student performance dataset."""
    np.random.seed(42)
    
    # Features
    hours_studied = np.random.uniform(1, 10, n_samples)
    previous_scores = np.random.uniform(40, 100, n_samples)
    extracurricular = np.random.choice(['Yes', 'No'], n_samples)
    sleep_hours = np.random.uniform(4, 9, n_samples)
    sample_papers = np.random.randint(0, 10, n_samples)
    
    # Target: Performance Index
    # Formula: Base + 2.5*Hours + 1.0*PrevScores + 0.5*Sleep + 1.5*Papers + RandomNoise
    # Bonus for Extracurricular
    
    performance_index = (10 + 
                         2.5 * hours_studied + 
                         0.8 * previous_scores + 
                         0.6 * sleep_hours + 
                         1.2 * sample_papers + 
                         np.random.normal(0, 2, n_samples))
    
    # Add bonus for extracurricular
    performance_index += np.where(extracurricular == 'Yes', 3, 0)
    
    # Clip to 0-100
    performance_index = np.clip(performance_index, 0, 100)
    
    df = pd.DataFrame({
        'Hours Studies': hours_studied,
        'Previous Scores': previous_scores,
        'Extracurricular Activities': extracurricular,
        'Sleep Hours': sleep_hours,
        'Sample Question Papers Practiced': sample_papers,
        'Performance Index': performance_index
    })
    
    # Save to CSV
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f"Synthetic data generated at {filepath}")
    return df

def load_data(filepath):
    """Loads data from CSV, generating it if it doesn't exist."""
    if not os.path.exists(filepath):
        print(f"File not found at {filepath}. Generating synthetic data...")
        return generate_synthetic_data(filepath)
    
    print(f"Loading data from {filepath}...")
    return pd.read_csv(filepath)

if __name__ == "__main__":
    # Test
    load_data(os.path.join("data", "student_performance.csv"))
