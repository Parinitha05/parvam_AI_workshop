# Simple text emotion classifier

This repository contains a small script to train a baseline emotion classifier from a semicolon-labeled text file (format: sentence;label per line).

Files added:
- `train.py` — training script that loads the data, trains a TF-IDF + LogisticRegression pipeline, evaluates on a test split, and saves the trained model.
- `requirements.txt` — Python dependencies.

Quick start (Windows PowerShell):

```powershell
python -m pip install -r .\requirements.txt
python .\train.py --data-file "c:\Users\Parinitha\Desktop\parvam\parvam_AI_workshop\train.txt" --model-out "c:\Users\Parinitha\Desktop\parvam\parvam_AI_workshop\model.joblib"
```

The script will print accuracy and a classification report and save the trained pipeline and label encoder into the specified joblib file.
