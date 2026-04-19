import logging
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import joblib

class MLTrainingAgent:
    def __init__(self, df):
        self.df = df
        self.logger = logging.getLogger("MLTrainingAgent")
        self.models = {}
        self.best_model = None

    def split_data(self):
        X = self.df.drop('churn', axis=1)
        y = self.df['churn']
        return train_test_split(X, y, test_size=0.2, random_state=42)

    def train_models(self, X_train, y_train):
        self.logger.info("Training models...")
        # Logistic Regression
        lr = LogisticRegression(max_iter=1000)
        lr_params = {'C': [0.1, 1, 10]}
        lr_grid = GridSearchCV(lr, lr_params, cv=3, scoring='f1')
        lr_grid.fit(X_train, y_train)
        self.models['LogisticRegression'] = lr_grid

        # Random Forest
        rf = RandomForestClassifier()
        rf_params = {'n_estimators': [50, 100], 'max_depth': [5, 10]}
        rf_grid = GridSearchCV(rf, rf_params, cv=3, scoring='f1')
        rf_grid.fit(X_train, y_train)
        self.models['RandomForest'] = rf_grid

        # XGBoost
        xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
        xgb_params = {'n_estimators': [50, 100], 'max_depth': [3, 5]}
        xgb_grid = GridSearchCV(xgb, xgb_params, cv=3, scoring='f1')
        xgb_grid.fit(X_train, y_train)
        self.models['XGBoost'] = xgb_grid

    def select_best_model(self, X_test, y_test):
        self.logger.info("Selecting best model...")
        best_score = 0
        for name, grid in self.models.items():
            score = grid.score(X_test, y_test)
            if score > best_score:
                best_score = score
                self.best_model = grid.best_estimator_
        self.logger.info(f"Best model: {self.best_model}")
        joblib.dump(self.best_model, "best_model.pkl")
        return self.best_model

    def get_models(self):
        return self.models
