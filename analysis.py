import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("dataset/health_data.csv")

risk_count = data["risk"].value_counts()

plt.figure(figsize=(6, 5))
risk_count.plot(kind="bar")

plt.title("Health Risk Distribution")
plt.xlabel("Risk Level")
plt.ylabel("Count")

plt.show()