from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn import preprocessing
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
import csv
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

app = Flask(__name__)

# Load and prepare the data
training = pd.read_csv('Data/Training.csv')
testing = pd.read_csv('Data/Testing.csv')
cols = training.columns[:-1]
x = training[cols]
y = training['prognosis']

# Prepare label encoder
le = preprocessing.LabelEncoder()
le.fit(y)
y = le.transform(y)

# Train the model
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.33, random_state=42)
clf = DecisionTreeClassifier()
clf.fit(x_train, y_train)

# Load additional data
severityDictionary = {}
description_list = {}
precautionDictionary = {}

def load_severity_dict():
    with open('MasterData/Symptom_severity.csv') as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=',')
        for row in csv_reader:
            try:
                severityDictionary[row[0]] = int(row[1])
            except:
                pass

def load_description():
    with open('MasterData/symptom_Description.csv') as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=',')
        for row in csv_reader:
            description_list[row[0]] = row[1]

def load_precaution():
    with open('MasterData/symptom_precaution.csv') as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=',')
        for row in csv_reader:
            precautionDictionary[row[0]] = [row[1], row[2], row[3], row[4]]

# Load all the data
load_severity_dict()
load_description()
load_precaution()

def predict_disease(symptoms):
    input_vector = np.zeros(len(cols))
    for symptom in symptoms:
        if symptom in cols:
            input_vector[cols.get_loc(symptom)] = 1
    
    prediction = clf.predict([input_vector])
    disease = le.inverse_transform(prediction)[0]
    return disease

def get_severity(symptoms, days):
    severity = sum(severityDictionary.get(symptom, 0) for symptom in symptoms)
    severity_score = (severity * days) / (len(symptoms) + 1)
    return severity_score > 13

@app.route('/')
def home():
    return render_template('index.html', symptoms=list(cols))

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    symptoms = data.get('symptoms', [])
    days = int(data.get('days', 1))
    
    if not symptoms:
        return jsonify({'error': 'No symptoms provided'})
    
    disease = predict_disease(symptoms)
    severity = get_severity(symptoms, days)
    
    response = {
        'disease': disease,
        'description': description_list.get(disease, 'No description available'),
        'precautions': precautionDictionary.get(disease, ['No precautions available']),
        'severity': severity
    }
    
    return jsonify(response)

if __name__ == '__main__':
    app.run(debug=True) 