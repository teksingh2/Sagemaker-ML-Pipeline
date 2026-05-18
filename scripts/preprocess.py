import argparse
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--filepath", type=str, default="/opt/ml/processing/input/data.csv")
    args = parser.parse_args()

    # 1. Ingest Data
    df = pd.read_csv(args.filepath)

    # 2. Train/Val/Test Split
    train_data, temp_data = train_test_split(df, test_size=0.3, random_state=42)
    val_data, test_data = train_test_split(temp_data, test_size=0.5, random_state=42)

    # 3. Feature Engineering & Preprocessing
    numeric_features = train_data.select_dtypes(include=['int64', 'float64']).columns.drop('target')
    categorical_features = train_data.select_dtypes(include=['object']).columns

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    # Fit and transform
    X_train = preprocessor.fit_transform(train_data.drop('target', axis=1))
    y_train = train_data['target'].values
    
    X_val = preprocessor.transform(val_data.drop('target', axis=1))
    y_val = val_data['target'].values
    
    X_test = preprocessor.transform(test_data.drop('target', axis=1))
    y_test = test_data['target'].values

    # Optional: In a true enterprise setup, you would write these processed 
    # features to the Amazon SageMaker Feature Store here via boto3.

    # 4. Save to output directories mapped by SageMaker
    pd.concat([pd.DataFrame(y_train), pd.DataFrame(X_train)], axis=1).to_csv("/opt/ml/processing/train/train.csv", index=False, header=False)
    pd.concat([pd.DataFrame(y_val), pd.DataFrame(X_val)], axis=1).to_csv("/opt/ml/processing/val/val.csv", index=False, header=False)
    pd.concat([pd.DataFrame(y_test), pd.DataFrame(X_test)], axis=1).to_csv("/opt/ml/processing/test/test.csv", index=False, header=False)