import pandas as pd

df = pd.read_csv("flights.csv",
                 names=['date','airline','source','destination','price','days_left'])

print(df.head())
