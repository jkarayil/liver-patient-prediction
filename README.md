# Liver Patient Prediction System

A machine learning system for predicting liver disease based on blood test indicators.

## Clinical Background

These parameters are blood test indicators that reflect how well the liver is functioning. When several of them move outside normal ranges together, they strongly suggest liver damage, inflammation, blockage, or reduced liver function.

### Key Features Explained

| Feature | What it Indicates | Liver Disease Pattern |
|---------|-------------------|----------------------|
| **Total Bilirubin** | Waste product processed by liver | High levels → liver unable to process bilirubin properly → jaundice |
| **Direct Bilirubin** | Processed bilirubin from liver | High levels → bile duct blockage or liver dysfunction |
| **Alkaline Phosphatase (ALP)** | Enzyme linked to bile ducts | Elevated in bile obstruction and liver disease |
| **SGPT / ALT** | Liver cell enzyme | High value → liver cell injury |
| **SGOT / AST** | Enzyme found in liver and muscles | High value → liver inflammation or damage |
| **Total Proteins** | Proteins produced partly by liver | Abnormal values may indicate poor liver synthesis |
| **Albumin** | Major protein made by liver | Low albumin → reduced liver function |
| **A/G Ratio** | Albumin vs globulin balance | Low ratio often seen in chronic liver disease |

## Installation & Setup

### 1. Create a Virtual Environment (recommended)
```bash
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # macOS/Linux
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Supabase Credentials (API only)
`frontend.py` no longer uses Supabase - it takes patient values directly
from the user. Only `api.py`'s standalone record-lookup endpoint needs
Supabase connection details, in `api.py` lines 9-11.

## How to Run

### Option 1: Run the API Server
```bash
python api.py
```
The Flask API will start at `http://127.0.0.1:5000`

**Available endpoint:**
- `GET /record/<row_number>` - Fetch a specific patient record

### Option 2: Run the Streamlit Frontend
```bash
streamlit run frontend.py
```
The app will open in your browser at `http://localhost:8501`

**Features:**
- Enter a patient's blood test values directly (age, gender, bilirubin, liver enzymes, proteins)
- Flags any entered value outside standard clinical reference ranges
- Predicts liver disease likelihood with a confidence score
- Shows which of the entered values most influenced that specific prediction

### Option 3: Train the Model
```bash
python liverpatient_training.py
```
This trains the logistic regression model and saves it as `model/liver_model.pkl`

## Project Structure
```
├── liverpatient_training.py   # Model training script
├── api.py                     # Flask REST API backend
├── frontend.py                # Streamlit web interface
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── data/                      # Dataset files
│   ├── liver_data.csv
│   └── inferencedata.csv
└── model/                     # Trained model storage
    └── liver_model.pkl
```

## How It Works

1. **Data**: Uses the Indian Liver Patient Dataset (ILPD) with blood test parameters
2. **Model**: Logistic Regression trained to identify liver disease patterns
3. **Prediction**: Analyzes combinations of blood test values to predict liver disease likelihood
4. **Deployment**: Accessible via REST API or interactive Streamlit interface
