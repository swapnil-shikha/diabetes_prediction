# ========================
#  IMPORTS
# ========================
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ========================
#  LOAD DATA
# ========================
df = pd.read_csv('diabetes.csv')

# ========================
#  STREAMLIT UI HEADERS
# ========================
st.title('Diabetes Checkup')
st.sidebar.header('Patient Data')
st.subheader('Training Data Stats')
st.write(df.describe())

# ========================
#  SPLIT DATA
# ========================
X = df.drop(['Outcome'], axis=1)
y = df['Outcome']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# ========================
#  USER INPUT FUNCTION
# ========================
def user_report():
    pregnancies = st.sidebar.slider('Pregnancies', 0, 17, 3)
    glucose = st.sidebar.slider('Glucose', 0, 200, 120)
    bp = st.sidebar.slider('Blood Pressure', 0, 122, 70)
    skinthickness = st.sidebar.slider('Skin Thickness', 0, 100, 20)
    insulin = st.sidebar.slider('Insulin', 0, 846, 79)
    bmi = st.sidebar.slider('BMI', 0, 67, 20)
    dpf = st.sidebar.slider('Diabetes Pedigree Function', 0.0, 2.4, 0.47)
    age = st.sidebar.slider('Age', 21, 88, 33)

    user_data = {
        'Pregnancies': pregnancies,
        'Glucose': glucose,
        'BloodPressure': bp,
        'SkinThickness': skinthickness,
        'Insulin': insulin,
        'BMI': bmi,
        'DiabetesPedigreeFunction': dpf,
        'Age': age
    }
    report_data = pd.DataFrame(user_data, index=[0])
    return report_data

# ========================
#  USER DATA
# ========================
user_data = user_report()
st.subheader('Patient Data')
st.write(user_data)

# ========================
#  MODEL TRAINING
# ========================
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
user_result = rf.predict(user_data)

# ========================
#  VISUALISATIONS
# ========================
st.title('Visualized Patient Report')

# Set color based on prediction
color = 'red' if user_result[0] == 1 else 'blue'

# Helper function for scatter plots
def plot_scatter(x_col, y_col, user_x, user_y, palette='viridis'):
    fig = plt.figure()
    ax = sns.scatterplot(x=x_col, y=y_col, data=df, hue='Outcome', palette=palette)
    plt.scatter(user_x, user_y, s=150, color=color, label='You')
    plt.title(f'{y_col} vs {x_col} (0 - Healthy, 1 - Unhealthy)')
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.legend()
    st.pyplot(fig)

# Plots
plot_scatter('Age', 'Pregnancies', user_data['Age'][0], user_data['Pregnancies'][0], palette='Greens')
plot_scatter('Age', 'Glucose', user_data['Age'][0], user_data['Glucose'][0], palette='magma')
plot_scatter('Age', 'BloodPressure', user_data['Age'][0], user_data['BloodPressure'][0], palette='Reds')
plot_scatter('Age', 'SkinThickness', user_data['Age'][0], user_data['SkinThickness'][0], palette='Blues')
plot_scatter('Age', 'Insulin', user_data['Age'][0], user_data['Insulin'][0], palette='rocket')
plot_scatter('Age', 'BMI', user_data['Age'][0], user_data['BMI'][0], palette='rainbow')
plot_scatter('Age', 'DiabetesPedigreeFunction', user_data['Age'][0], user_data['DiabetesPedigreeFunction'][0], palette='YlOrBr')

# ========================
#  OUTPUT
# ========================
st.subheader('Your Report:')
output = 'You are Diabetic' if user_result[0] == 1 else 'You are not Diabetic'
st.title(output)

st.subheader('Model Accuracy:')
st.write(f"{accuracy_score(y_test, rf.predict(X_test))*100:.2f}%")
