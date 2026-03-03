import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression

# Create dataset
data = {
    "Hours": [1, 2, 3, 4, 5, 6, 7, 8],
    "Marks": [35, 40, 50, 60, 65, 75, 85, 90]
}

df = pd.DataFrame(data)

X = df[["Hours"]]
Y = df["Marks"]

model = LinearRegression()
model.fit(X, Y)

hours_input = float(input("Enter study hours: "))
predicted = model.predict(np.array([[hours_input]]))

print("Predicted Marks:", predicted[0])

plt.scatter(X, Y)
plt.plot(X, model.predict(X))
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Student Marks Prediction")
plt.show()