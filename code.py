# Task 1: Data Cleaning & Preprocessing (Titanic Dataset)

# 1. Import libraries and load the dataset
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("Titanic-Dataset.csv")
print(df.head())

# 2. Explore the data
df.info()                      # data types and non-null counts
print(df.isnull().sum())       # number of nulls in each column
print(df.describe())           # summary statistics

# 3. Handle missing values
df["Age"] = df["Age"].fillna(df["Age"].median())                 # median for Age
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0]) # mode for Embarked
df = df.drop(columns=["Cabin", "PassengerId"], errors="ignore")  # too many nulls / not useful
print(df.isnull().sum())       # every column should show 0

# 4. Encode categorical features
df = df.drop(columns=["Name", "Ticket"], errors="ignore")        # unique text, not useful
df = pd.get_dummies(df, columns=["Sex", "Embarked"], drop_first=True)
print(df.head())

# 5. Scale numeric features (standardization)
scaler = StandardScaler()
df[["Age", "Fare"]] = scaler.fit_transform(df[["Age", "Fare"]])
print(df.head())

# 6. Detect and remove outliers (IQR method)
os.makedirs("screenshots", exist_ok=True)

# Boxplot BEFORE removing outliers
plt.figure(figsize=(8, 4))
sns.boxplot(data=df[["Age", "Fare"]])
plt.title("Before outlier removal")
plt.savefig("screenshots/boxplot_before.png")
plt.show()

# IQR for Age
Q1_age = df["Age"].quantile(0.25)
Q3_age = df["Age"].quantile(0.75)
IQR_age = Q3_age - Q1_age
df = df[(df["Age"] >= Q1_age - 1.5 * IQR_age) & (df["Age"] <= Q3_age + 1.5 * IQR_age)]

# IQR for Fare
Q1_fare = df["Fare"].quantile(0.25)
Q3_fare = df["Fare"].quantile(0.75)
IQR_fare = Q3_fare - Q1_fare
df = df[(df["Fare"] >= Q1_fare - 1.5 * IQR_fare) & (df["Fare"] <= Q3_fare + 1.5 * IQR_fare)]

# Boxplot AFTER removing outliers
plt.figure(figsize=(8, 4))
sns.boxplot(data=df[["Age", "Fare"]])
plt.title("After outlier removal")
plt.savefig("screenshots/boxplot_after.png")
plt.show()

print("Final shape:", df.shape)

# 7. Save the cleaned dataset
df.to_csv("titanic_cleaned.csv", index=False)
print("Saved titanic_cleaned.csv")
