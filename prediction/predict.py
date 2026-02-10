import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# ... rest of your code ...



import joblib

model = joblib.load('model/Classification.pkl')
hours = float(input("Enter the number hours you have studied :"))
result = model.predict([[hours]])[0]
probability = model.predict_proba([[hours]])[0][1]

print(f"The probability is: {probability:.2%}")

if result ==1 :
  print("You have passed.🥳")
else:
  print("You have failed, better luck next time.😔")