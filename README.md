# Task 1: Data Cleaning & Preprocessing

## Objective
Clean and prepare a raw dataset for machine learning by handling missing values, encoding categorical features, scaling numeric features, and removing outliers.

## Dataset
Titanic Dataset (`titanic.csv`): 891 rows, with passenger details such as age, sex, fare, and class.

## Tools Used
Python, Pandas, NumPy, Matplotlib, Seaborn

## Steps Performed
1. **Explored the data:** checked shape, data types, and null counts using `info()` and `isnull().sum()`.
2. **Handled missing values:** filled `Age` with the median and `Embarked` with the mode, and dropped `Cabin` (too many nulls).
3. **Encoded categorical features:** applied one-hot encoding to `Sex` and `Embarked`.
4. **Scaled numeric features:** standardized `Age` and `Fare` using `StandardScaler`.
5. **Handled outliers:** visualized with boxplots and removed outliers using the IQR method.

## Files
- `task1.ipynb`: code and outputs
- `titanic.csv`: original dataset
- `titanic_cleaned.csv`: cleaned dataset
- `screenshots/`: boxplots before and after outlier removal

## Key Learnings
- Different types of missing data and how to impute them
- One-hot vs label encoding
- Normalization vs standardization
- Detecting outliers with boxplots and the IQR rule
- Why preprocessing directly affects model accuracy

## Author
Chakali Brahmaiah
