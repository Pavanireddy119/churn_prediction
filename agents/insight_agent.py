import logging
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

class InsightAgent:
    def __init__(self, model, df):
        self.model = model
        self.df = df
        self.logger = logging.getLogger("InsightAgent")

    def feature_importance(self):
        self.logger.info("Analyzing feature importance...")
        if hasattr(self.model, "feature_importances_"):
            importances = self.model.feature_importances_
        elif hasattr(self.model, "coef_"):
            importances = self.model.coef_[0]
        else:
            self.logger.warning("Model does not support feature importances.")
            return None
        features = self.df.drop('churn', axis=1).columns
        imp_df = pd.DataFrame({'feature': features, 'importance': importances})
        imp_df = imp_df.sort_values('importance', ascending=False)
        plt.figure(figsize=(8, 4))
        sns.barplot(x='importance', y='feature', data=imp_df)
        plt.title("Feature Importance")
        plt.tight_layout()
        plt.savefig("feature_importance.png")
        plt.close()
        return imp_df

    def generate_insights(self):
        self.logger.info("Generating business insights...")
        insights = []
        churned = self.df[self.df['churn'] == 1]
        if churned['active_member'].mean() < 0.5:
            insights.append("High churn among low active members.")
        if churned['products_number'].mean() < self.df['products_number'].mean():
            insights.append("Customers with fewer products churn more.")
        return insights

    def recommendations(self):
        self.logger.info("Providing recommendations...")
        return [
            "Increase engagement for inactive members.",
            "Promote cross-selling to increase products per customer."
        ]
