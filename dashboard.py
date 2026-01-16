import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

st.set_page_config(page_title="Mood vs Productivity Dashboard", layout="wide")

st.title("Mood vs Productivity Dashboard")

# Load data
df = pd.read_excel("mood_productivity.xlsx")

# Rename for internal calculations
df_corr = df.rename(columns={
    "Mood (1–5)": "Mood",
    "Screen Time (hrs)": "Screen_Time",
    "Productivity Hours": "Productivity",
    "Sleep Hours": "Sleep"
})

st.subheader("📌 Your Data Preview")
st.dataframe(df, use_container_width=True)

# ----------------------------------------------------------------------
# 🔥 SUMMARY CARDS (C)
# ----------------------------------------------------------------------
avg_mood = round(df_corr['Mood'].mean(), 2)
avg_productivity = round(df_corr['Productivity'].mean(), 2)
avg_sleep = round(df_corr['Sleep'].mean(), 2)
avg_screen = round(df_corr['Screen_Time'].mean(), 2)

colA, colB, colC, colD = st.columns(4)

colA.metric("Average Mood", avg_mood)
colB.metric("Avg Productivity (hrs)", avg_productivity)
colC.metric("Avg Sleep (hrs)", avg_sleep)
colD.metric("Avg Screen Time (hrs)", avg_screen)

# ----------------------------------------------------------------------
# 🔥 1st ROW → Heatmap + Mood vs Productivity (E - horizontal layout)
# ----------------------------------------------------------------------
row1_col1, row1_col2 = st.columns(2)

with row1_col1:
    st.subheader("🔥 Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(df_corr.corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

with row1_col2:
    st.subheader("😊 Mood vs Productivity")
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    sns.scatterplot(x="Mood (1–5)", y="Productivity Hours", data=df, ax=ax2)
    st.pyplot(fig2)

# ----------------------------------------------------------------------
# 🔥 2nd ROW → Sleep vs Mood + Screen Time vs Productivity (E)
# ----------------------------------------------------------------------
row2_col1, row2_col2 = st.columns(2)

with row2_col1:
    st.subheader("😴 Sleep vs Mood")
    fig3, ax3 = plt.subplots(figsize=(6, 4))
    sns.scatterplot(x="Sleep Hours", y="Mood (1–5)", data=df, ax=ax3)
    st.pyplot(fig3)

with row2_col2:
    st.subheader("📱 Screen Time vs Productivity")
    fig4, ax4 = plt.subplots(figsize=(6, 4))
    sns.scatterplot(x="Screen Time (hrs)", y="Productivity Hours", data=df, ax=ax4)
    st.pyplot(fig4)

# ----------------------------------------------------------------------
# 🔥 (B) TREND LINE CHARTS – Mood, Productivity, Screen Time, Sleep
# ----------------------------------------------------------------------
st.subheader("📈 Trends Over Days")

trend_col1, trend_col2 = st.columns(2)

with trend_col1:
    st.write("Mood (1–5) Trend")
    fig5, ax5 = plt.subplots()
    sns.lineplot(data=df, x=df.index, y="Mood (1–5)", ax=ax5)
    st.pyplot(fig5)

with trend_col2:
    st.write("Productivity Hours Trend")
    fig6, ax6 = plt.subplots()
    sns.lineplot(data=df, x=df.index, y="Productivity Hours", ax=ax6)
    st.pyplot(fig6)

trend_col3, trend_col4 = st.columns(2)

with trend_col3:
    st.write("Sleep Hours Trend")
    fig7, ax7 = plt.subplots()
    sns.lineplot(data=df, x=df.index, y="Sleep Hours", ax=ax7)
    st.pyplot(fig7)

with trend_col4:
    st.write("Screen Time Trend")
    fig8, ax8 = plt.subplots()
    sns.lineplot(data=df, x=df.index, y="Screen Time (hrs)", ax=ax8)
    st.pyplot(fig8)

# ----------------------------------------------------------------------
# 🔥 (D) ML PREDICTION → Predict Tomorrow's Productivity
# ----------------------------------------------------------------------
st.subheader("🤖 Predict Tomorrow’s Productivity")

# Prepare ML data
X = df_corr[['Mood', 'Sleep', 'Screen_Time']]
y = df_corr['Productivity']

model = LinearRegression()
model.fit(X, y)

# User Inputs
colP1, colP2, colP3 = st.columns(3)

mood_input = colP1.slider("Mood for tomorrow (1–5)", 1, 5, 3)
sleep_input = colP2.slider("Sleep Hours expected", 1, 12, 7)
screen_input = colP3.slider("Screen Time expected (hrs)", 0, 15, 4)

prediction = model.predict([[mood_input, sleep_input, screen_input]])[0]
prediction = round(float(prediction), 2)

st.write(f"### 🔮 Predicted Productivity: **{prediction} hours**")
