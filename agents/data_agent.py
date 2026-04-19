import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import logging

class DataAgent:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.logger = logging.getLogger("DataAgent")

    def load_data(self):
        self.logger.info("Loading data...")
        self.df = pd.read_csv(self.data_path)
        return self.df

    def preprocess(self):
        self.logger.info("Preprocessing data...")
        df = self.df.copy()
        df.drop('customer_id', axis=1, inplace=True)
        df.fillna(df.median(numeric_only=True), inplace=True)
        for col in ['country', 'gender']:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
        scaler = StandardScaler()
        features = df.drop('churn', axis=1)
        df[features.columns] = scaler.fit_transform(features)
        self.df = df
        return df

    def get_data(self):
        return self.df
