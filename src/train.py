import os
import pandas as pd
import yaml
import joblib
from sklearn.ensemble import RandomForestClassifier

def main():
    # Load params
    with open('params.yaml', 'r') as f:
        params = yaml.safe_load(f)['train']
        
    n_estimators = params['n_estimators']
    max_depth = params['max_depth']
    random_state = params['random_state']

    # Load training data
    train_df = pd.read_csv('data/train.csv')
    
    # Assuming 'target' is the dependent variable from sklearn's dataset
    X_train = train_df.drop('target', axis=1)
    y_train = train_df['target']

    # Train model
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state
    )
    clf.fit(X_train, y_train)

    os.makedirs('models', exist_ok=True)
    
    # Save model
    joblib.dump(clf, 'models/model.pkl')
    print("Model trained and saved to models/model.pkl")

if __name__ == '__main__':
    main()
