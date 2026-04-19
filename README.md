# Agent-Based Customer Churn Prediction System

## Overview
This project predicts customer churn using a multi-agent Python system. Each agent automates a part of the ML pipeline: data cleaning, model training, evaluation, insight generation, prediction, and dashboard export. Optionally, a FastAPI web interface is provided.

## Folder Structure
```
churn_prediction/
│
├── agents/
│   ├── data_agent.py
│   ├── ml_training_agent.py
│   ├── evaluation_agent.py
│   ├── insight_agent.py
│   ├── prediction_agent.py
│   └── dashboard_agent.py
│
├── api/
│   ├── main.py
│   └── templates/
│       └── index.html
│
├── churn_data.csv
├── main.py
├── requirements.txt
└── README.md
```

## How to Run
1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Place your dataset as `churn_data.csv` in the root folder.
3. Run the main pipeline:
   ```
   python main.py
   ```
4. To start the API server:
   ```
   uvicorn api.main:app --reload
   ```
   Then open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) in your browser.

## Agents
- **DataAgent**: Loads and preprocesses data.
- **MLTrainingAgent**: Trains and selects the best model.
- **EvaluationAgent**: Evaluates model performance.
- **InsightAgent**: Analyzes feature importance and generates business insights.
- **PredictionAgent**: Predicts churn for new customers.
- **DashboardAgent**: Exports data and KPIs for dashboarding.

## Output
- Model evaluation metrics
- Feature importance plot
- Business insights and recommendations
- Sample prediction
- Dashboard-ready CSV
- Web API for predictions

## Sample Output
- Evaluation Results: `{ 'Accuracy': 0.86, ... }`
- Insights: `[ 'High churn among low active members.', ... ]`
- Recommendations: `[ 'Increase engagement...', ... ]`
- Sample Prediction: `{ 'probability': 0.72, 'result': 'Churn' }`
- KPIs: `{ 'churn_rate': 0.21, ... }`

---

For questions, contact the project maintainer.
