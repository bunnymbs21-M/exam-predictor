import pandas as pd
import joblib 
from model.model1 import create_model

data = pd.read_csv('data/result_data.csv')
x = data[['hours']]
y = data['result']

model = create_model()
model.fit(x,y)

joblib.dump(model,'model/Classification.pkl')
print("Model has been trained and saved successfully.")