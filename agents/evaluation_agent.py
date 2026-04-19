import logging
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

class EvaluationAgent:
    def __init__(self, model, X_test, y_test):
        self.model = model
        self.X_test = X_test
        self.y_test = y_test
        self.logger = logging.getLogger("EvaluationAgent")

    def evaluate(self):
        self.logger.info("Evaluating model...")
        y_pred = self.model.predict(self.X_test)
        results = {
            "Accuracy": accuracy_score(self.y_test, y_pred),
            "Precision": precision_score(self.y_test, y_pred),
            "Recall": recall_score(self.y_test, y_pred),
            "F1 Score": f1_score(self.y_test, y_pred),
            "Confusion Matrix": confusion_matrix(self.y_test, y_pred)
        }
        for k, v in results.items():
            self.logger.info(f"{k}: {v}")
        return results
