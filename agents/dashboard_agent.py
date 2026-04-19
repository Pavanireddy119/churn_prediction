import pandas as pd
import logging

class DashboardAgent:
    def __init__(self, df, predictions=None):
        self.df = df
        self.predictions = predictions
        self.logger = logging.getLogger("DashboardAgent")

    def export_for_dashboard(self):
        self.logger.info("Exporting data for dashboard...")
        export_df = self.df.copy()
        if self.predictions is not None:
            export_df['prediction'] = self.predictions
        export_df.to_csv("dashboard_data.csv", index=False)
        return "dashboard_data.csv"

    def kpis(self):
        churn_rate = self.df['churn'].mean()
        active_rate = self.df['active_member'].mean()
        country_churn = self.df.groupby('country')['churn'].mean()
        return {
            "churn_rate": churn_rate,
            "active_rate": active_rate,
            "country_churn": country_churn.to_dict()
        }
