import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import re

df = pd.read_excel("mood_productivity.xlsx")

# --- Convert "Screen Time (hrs)" into number ---
def convert_screen_time(x):
    hr = re.search(r'(\d+)hr', x)
    mn = re.search(r'(\d+)min', x)

    hours = int(hr.group(1)) if hr else 0
    minutes = int(mn.group(1)) if mn else 0

    return hours + minutes/60

df["Screen_Time_Hours"] = df["Screen Time (hrs)"].apply(convert_screen_time)

# --- Convert Productivity Hours into number ---
def convert_productivity(x):
    hr = re.search(r'(\d+)hrs', x)
    mn = re.search(r'(\d+)min', x)

    hours = int(hr.group(1)) if hr else 0
    minutes = int(mn.group(1)) if mn else 0

    return hours + minutes/60

df["Productivity_Hours"] = df["Productivity Hours"].apply(convert_productivity)

# NOW SAFE TO DO CORRELATION
print("\nCleaned Data:")
print(df.head())

print("\nCorrelation Matrix:")
print(df[["Mood (1–5)", "Sleep Hours", "Steps", "Screen_Time_Hours", "Productivity_Hours"]].corr())

sns.scatterplot(x="Mood (1–5)", y="Productivity Hours", data=df)
plt.title("Mood vs Productivity")
plt.show()

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation between Mood, Sleep, Screen Time & Productivity")
plt.show()

sns.scatterplot(x="Mood (1–5)", y="Productivity Hours", data=df)
plt.show()

sns.scatterplot(x="Screen Time", y="Productivity Hours", data=df)
plt.show()

sns.scatterplot(x="Sleep Hours", y="Mood (1–5)", data=df)
plt.show()

from sklearn.linear_model import LinearRegression

X = df[['Mood (1–5)', 'Sleep Hours', 'Screen Time']]
y = df['Productivity Hours']

model = LinearRegression()
model.fit(X, y)

print("Prediction for sample day:", model.predict([[3, 7, 5]]))
