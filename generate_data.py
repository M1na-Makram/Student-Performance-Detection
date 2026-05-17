import pandas as pd
import numpy as np
import os

def generate():
    print("Generating synthetic student performance dataset...")
    np.random.seed(42)
    n = 1000

    study_hours = np.random.normal(5, 2.5, n).clip(0, 15)
    attendance = np.random.normal(80, 15, n).clip(0, 100)
    previous_score = np.random.normal(70, 15, n).clip(0, 100)
    sleep_hours = np.random.normal(7, 1.5, n).clip(4, 12)
    extracurricular = np.random.randint(0, 2, n)

    # Simplified decision boundary to determine pass/fail
    score = (0.35 * (study_hours / 15) + 
             0.35 * (attendance / 100) + 
             0.20 * (previous_score / 100) + 
             0.05 * (sleep_hours / 12) + 
             0.05 * extracurricular)
             
    pass_fail = (score > 0.58).astype(int)

    df = pd.DataFrame({
        'Study_Hours': study_hours,
        'Attendance': attendance,
        'Previous_Score': previous_score,
        'Sleep_Hours': sleep_hours,
        'Extracurricular': extracurricular,
        'Pass': pass_fail
    })

    # Introduce some missing values (5% in specific columns)
    for col in ['Study_Hours', 'Attendance', 'Previous_Score']:
        idx = np.random.choice(df.index, size=int(n*0.05), replace=False)
        df.loc[idx, col] = np.nan

    # Save to CSV
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, 'student_data.csv')
    df.to_csv(csv_path, index=False)
    print(f"Dataset generated and saved to {csv_path}")

if __name__ == "__main__":
    generate()
