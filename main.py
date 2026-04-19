import logging
from agents.data_agent import DataAgent
from agents.ml_training_agent import MLTrainingAgent
from agents.evaluation_agent import EvaluationAgent
from agents.insight_agent import InsightAgent
from agents.prediction_agent import PredictionAgent
from agents.dashboard_agent import DashboardAgent

def setup_logging():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(levelname)s: %(message)s')

def main():
    setup_logging()
    # Data Agent
    data_agent = DataAgent("churn_data.csv")
    data_agent.load_data()
    df = data_agent.preprocess()

    # ML Training Agent
    ml_agent = MLTrainingAgent(df)
    X_train, X_test, y_train, y_test = ml_agent.split_data()
    ml_agent.train_models(X_train, y_train)
    best_model = ml_agent.select_best_model(X_test, y_test)

    # Evaluation Agent
    eval_agent = EvaluationAgent(best_model, X_test, y_test)
    results = eval_agent.evaluate()
    print("Evaluation Results:", results)

    # Insight Agent
    insight_agent = InsightAgent(best_model, df)
    feature_imp = insight_agent.feature_importance()
    insights = insight_agent.generate_insights()
    recs = insight_agent.recommendations()
    print("Insights:", insights)
    print("Recommendations:", recs)

    # Prediction Agent (example)
    sample_input = X_test.iloc[0].tolist()
    pred_agent = PredictionAgent("best_model.pkl")
    prediction = pred_agent.predict(sample_input)
    print("Sample Prediction:", prediction)

    # Dashboard Agent
    dash_agent = DashboardAgent(df)
    dash_agent.export_for_dashboard()
    print("KPIs:", dash_agent.kpis())

if __name__ == "__main__":
    main()
