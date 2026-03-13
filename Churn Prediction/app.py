#Gender = 1 Female, 0 Male
#Churn = 1 Yes, 0 No
#Scaler saved as scaler.pkl
#best model is saved as model.pkl
#order of X is 'Age', 'Gender', 'Tenure', 'MonthlyCharges'

import streamlit as st
import joblib
import numpy as np

scaler= joblib.load("scaler.pkl")
model = joblib.load("model.pkl")

st.title("Churn Prediction App")

st.divider()

st.write("Enter Values to get Prediction.")

st.divider()

age = st.number_input("Enter Age", min_value=10, max_value=100, value=30)

gender= st.selectbox("Select the Gender",["Male","Female"])

tenure= st.number_input("Enter Tenure",min_value=0,max_value=130,value=10)

monthlycharge=st.number_input("Enter Monthly Charge",min_value=30,max_value=150)

st.divider()

predictbtn= st.button("Predict")

if predictbtn:
    
    genderselect= 1 if gender=="female" else 0
    X=[age,genderselect,tenure,monthlycharge]
    X1=np.array(X)
    X_array = scaler.transform([X1])
    prediction = model.predict(X_array)[0]
    result= "Yes" if prediction==1 else "No"

    st.write(f"Predicted : {result}")

else:
    st.write("Please enter all values")