from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

import joblib
import numpy as np
import smtplib
from email.mime.text import MIMEText


app = FastAPI()
templates = Jinja2Templates(directory="api/templates")
model = joblib.load("best_model.pkl")

# For user-friendly dropdowns
COUNTRY_MAP = {0: "France", 1: "Spain", 2: "Germany"}
GENDER_MAP = {0: "Female", 1: "Male"}


@app.get("/", response_class=HTMLResponse)
def form_get(request: Request):
    # Provide default values for the form
    default_values = {
        "credit_score": "",
        "country": "0",
        "gender": "0",
        "age": "",
        "tenure": "",
        "balance": "",
        "products_number": "",
        "credit_card": "1",
        "active_member": "1",
        "estimated_salary": ""
    }
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "result": None,
            "country_map": COUNTRY_MAP,
            "gender_map": GENDER_MAP,
            **default_values
        }
    )

@app.post("/", response_class=HTMLResponse)
def predict(
    request: Request,
    credit_score: float = Form(...),
    country: int = Form(...),
    gender: int = Form(...),
    age: float = Form(...),
    tenure: float = Form(...),
    balance: float = Form(...),
    products_number: float = Form(...),
    credit_card: int = Form(...),
    active_member: int = Form(...),
    estimated_salary: float = Form(...)
):
    input_data = np.array([[credit_score, country, gender, age, tenure, balance, products_number, credit_card, active_member, estimated_salary]])
    prob = model.predict_proba(input_data)[0][1]

    # Custom logic: consider multiple features for churn alert
    # If model predicts churn OR (credit_score < 600, or balance < 1000, or products_number <= 1, or not a credit card holder)
    custom_churn = False
    reasons = []
    if prob > 0.5:
        custom_churn = True
        reasons.append("Model prediction")
    if credit_score < 600:
        custom_churn = True
        reasons.append("Low credit score")
    if balance < 1000:
        custom_churn = True
        reasons.append("Low balance")
    if products_number <= 1:
        custom_churn = True
        reasons.append("Few products")
    if credit_card == 0:
        custom_churn = True
        reasons.append("No credit card")

    result = "Customer will LEAVE" if custom_churn else "Customer will STAY"

    # Retain form values
    form_values = {
        "credit_score": credit_score,
        "country": str(country),
        "gender": str(gender),
        "age": age,
        "tenure": tenure,
        "balance": balance,
        "products_number": products_number,
        "credit_card": str(credit_card),
        "active_member": str(active_member),
        "estimated_salary": estimated_salary
    }

    alert_message = None
    if custom_churn:
        alert_message = "ALERT: This customer is predicted to LEAVE! "
        if reasons:
            alert_message += "Reasons: " + ", ".join(reasons)

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "result": result,
            "alert_message": alert_message,
            "country_map": COUNTRY_MAP,
            "gender_map": GENDER_MAP,
            **form_values
        }
    )


