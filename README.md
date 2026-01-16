# Student Performance Prediction System

A modular machine learning project to predict student performance based on study habits and other factors. Built with Python and Scikit-Learn.

## Features
- **Modular Design**: Separated concerns for data loading, preprocessing, training, and prediction.
- **Synthetic Data**: Automatically generates a dataset if none is provided.
- **Model**: Uses Linear Regression (can be easily swapped).
- **CLI**: Command-line interface for training and prediction.

## Project Structure
```
├── data/               # Contains dataset (generated automatically)
├── models/             # Saved models and preprocessors
├── src/                # Source code
│   ├── data_loader.py
│   ├── preprocessor.py
│   ├── model_trainer.py
│   └── predictor.py
├── main.py             # Entry point
└── requirements.txt    # Dependencies
```

## Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Train the Model
This will generate synthetic data (if missing), train the model, and save it to the `models/` directory.
```bash
python main.py train
```

### 2. Make a Prediction
Predict the Performance Index (0-100) for a student.

```bash
python main.py predict --hours 7 --scores 85 --activities Yes --sleep 8 --papers 5
```

**Arguments:**
- `--hours`: Hours studied (float)
- `--scores`: Previous scores (float)
- `--activities`: Extracurricular activities (Yes/No)
- `--sleep`: Sleep hours (float)
- `--papers`: Sample papers practiced (int)

## License
MIT
