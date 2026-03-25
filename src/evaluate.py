import os
import pandas as pd
import joblib
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def main():
    # Load test data
    test_df = pd.read_csv('data/test.csv')
    X_test = test_df.drop('target', axis=1)
    y_test = test_df['target']

    # Load model
    clf = joblib.load('models/model.pkl')

    # Predict
    y_pred = clf.predict(X_test)

    # Calculate metrics (macro average used for multi-class classification)
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='macro'),
        'recall': recall_score(y_test, y_pred, average='macro'),
        'f1': f1_score(y_test, y_pred, average='macro')
    }

    os.makedirs('metrics', exist_ok=True)

    # Save metrics
    with open('metrics/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
        
    print("Metrics calculated and saved to metrics/metrics.json")
    print(json.dumps(metrics, indent=4))

if __name__ == '__main__':
    main()
