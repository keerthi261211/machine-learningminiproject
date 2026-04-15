# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Step 1: Load dataset (IMPORTANT FIX: add column names)
df = pd.read_csv("flights.csv",
                 names=['date','airline','source','destination','price','days_left'])

# Step 2: Convert date column
df['date'] = pd.to_datetime(df['date'])

# Step 3: Check data
print("First 5 rows:")
print(df.head())

# Step 4: Select features and target
X = df[['days_left']]   # Independent variable
y = df['price']         # Dependent variable

# Step 5: Train model
model = LinearRegression()
model.fit(X, y)

# Step 6: Predict values
df['predicted_price'] = model.predict(X)

# Step 7: Print output
print("\nPredicted values:")
print(df[['days_left','price','predicted_price']])

# Step 8: Graph (IMPORTANT for your project)
plt.scatter(df['days_left'], df['price'], label="Actual Price")
plt.plot(df['days_left'], df['predicted_price'], label="Predicted Line")

plt.xlabel("Days Left")
plt.ylabel("Price")
plt.title("Flight Price Prediction")
plt.legend()

plt.show()