import os
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
import yaml

def main():
    # Load params
    with open('params.yaml', 'r') as f:
        params = yaml.safe_load(f)['prepare']
        
    random_state = params['random_state']
    test_size = params['test_size']

    os.makedirs('data', exist_ok=True)

    # Load Wine dataset (built-in)
    wine = load_wine(as_frame=True)
    df = wine.frame

    # Save raw data
    df.to_csv('data/raw.csv', index=False)
    print("Saved raw data to data/raw.csv")

    # Split data
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state)
    
    # Save splits
    train_df.to_csv('data/train.csv', index=False)
    test_df.to_csv('data/test.csv', index=False)
    
    print(f"Data split {1-test_size}:{test_size} and saved to data/train.csv and data/test.csv")

if __name__ == '__main__':
    main()
