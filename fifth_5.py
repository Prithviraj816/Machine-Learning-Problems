# Develop a machine learning model using Linear Regression to predict house prices based on various features such as area, number of rooms, location, and other relevant factors. Perform data preprocessing, train the model, and evaluate its performance.(Dataset: Housing.csv)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_csv("housing.csv")

# Fix missing values
df.fillna(df.mean(), inplace=True)

X = df.drop("Price", axis=1)
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

print("R2 Score:", model.score(X_test, y_test))