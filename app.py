from flask import Flask, render_template, request
import pickle
import numpy as np
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

# Load trained model
with open('credit_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Feature order must match training
cols = ['Gender', 'Age', 'Loan_Amount', 'Loan_Tenure_Months', 'Repayment_Rate',
        'Previous_Loan_Default', 'Loan_Utilization_Ratio', 'Repeat_Borrower',
        'Electricity_Usage_kWh', 'Mobile_Recharge_Freq', 'Mobile_Recharge_Amt',
        'Utility_Bill_Timeliness', 'Govt_Survey_Income_Bracket', 'Region_Type', 'Risk_Band']

# Dummy scaler (replace with saved scaler if you have one)
scaler = StandardScaler()
scaler.fit(np.zeros((1, len(cols))))  # just to match dimensions

# Mapping categorical inputs to numeric
gender_map = {'Male': 0, 'Female': 1}
income_map = {'Low': 0, 'Middle': 0.5, 'High': 1}
region_map = {'Rural': 0, 'Semi-Urban': 0.5, 'Urban': 1}
risk_map = {'Low Risk–High Need':0, 'Medium Risk':1, 'Low Risk–Low Need':2, 'High Risk–High Need':3}

@app.route("/", methods=["GET", "POST"])
def index():
    prediction_text = None
    if request.method == "POST":
        try:
            # Collect input and map categorical
            input_data = [
                gender_map[request.form.get('Gender')],
                float(request.form.get('Age')),
                float(request.form.get('Loan_Amount')),
                float(request.form.get('Loan_Tenure_Months')),
                float(request.form.get('Repayment_Rate')),
                float(request.form.get('Previous_Loan_Default')),
                float(request.form.get('Loan_Utilization_Ratio')),
                float(request.form.get('Repeat_Borrower')),
                float(request.form.get('Electricity_Usage_kWh')),
                float(request.form.get('Mobile_Recharge_Freq')),
                float(request.form.get('Mobile_Recharge_Amt')),
                float(request.form.get('Utility_Bill_Timeliness')),
                income_map[request.form.get('Govt_Survey_Income_Bracket')],
                region_map[request.form.get('Region_Type')],
                risk_map[request.form.get('Risk_Band')]
            ]

            # Scale input
            input_scaled = scaler.transform([input_data])

            # Predict score
            prediction = model.predict(input_scaled)[0]
            prediction = round(float(prediction), 2)

            # Risk level based on 0-100 scale
            if prediction >= 85:
                risk_level = "Excellent - Low Risk"
                color = "#4CAF50"
            elif prediction >= 70:
                risk_level = "Good - Low Risk"
                color = "#66BB6A"
            elif prediction >= 60:
                risk_level = "Fair - Medium Risk"
                color = "#FF9800"
            elif prediction >= 50:
                risk_level = "Below Average - Medium Risk"
                color = "#FF5722"
            else:
                risk_level = "Poor - High Risk"
                color = "#F44336"

            prediction_text = {
                "score": prediction,
                "risk_level": risk_level,
                "color": color
            }
        except Exception as e:
            prediction_text = {"score": "Error", "risk_level": str(e), "color": "red"}

    return render_template("index.html", prediction_text=prediction_text)

if __name__ == "__main__":
    app.run(debug=True)
