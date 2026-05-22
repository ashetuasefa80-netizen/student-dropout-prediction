"""
Generate synthetic student dropout dataset for training/testing.
Based on: Machine Learning-Based Early Prediction of Student Dropout
Madda Walabu University - Mulisa Zenbaba & Ashetu Asefa (2026)
"""

import pandas as pd
import numpy as np

np.random.seed(42)
N = 500

gender = np.random.choice(['Male', 'Female'], N)
department = np.random.choice(['Computer Science', 'Engineering', 'Business', 'Natural Science', 'Social Science'], N)
family_income = np.random.choice(['Low', 'Medium', 'High'], N, p=[0.4, 0.4, 0.2])

attendance_rate = np.random.normal(75, 15, N).clip(20, 100)
gpa = np.random.normal(2.5, 0.8, N).clip(0.0, 4.0)
assignment_score = np.random.normal(65, 18, N).clip(0, 100)
previous_failures = np.random.choice([0, 1, 2, 3, 4], N, p=[0.5, 0.25, 0.15, 0.07, 0.03])

# Dropout probability influenced by features
dropout_score = (
    -0.05 * attendance_rate
    - 1.5 * gpa
    - 0.02 * assignment_score
    + 0.8 * previous_failures
    + 0.5 * (family_income == 'Low').astype(int)
    + 6.5                               # bias tuned for ~35% dropout rate
)
dropout_prob = 1 / (1 + np.exp(-dropout_score))
dropout_status = (np.random.rand(N) < dropout_prob).astype(int)

df = pd.DataFrame({
    'Gender': gender,
    'Department': department,
    'Family_Income': family_income,
    'Attendance_Rate': attendance_rate.round(2),
    'GPA': gpa.round(2),
    'Assignment_Score': assignment_score.round(2),
    'Previous_Failures': previous_failures,
    'Dropout_Status': dropout_status
})

df.to_csv('student_dropout_dataset.csv', index=False)
print(f"Dataset generated: {N} records")
print(f"Dropout rate: {dropout_status.mean():.1%}")
print(df.head())
