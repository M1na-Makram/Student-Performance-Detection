# Project Report: Student Performance Prediction 🎓

## 1. Project Title
**Student Performance Prediction** - An interactive AI-powered web application to predict whether a student will pass or fail based on their academic and personal features.

## 2. Objective
The main objective of this project is to develop a machine learning model capable of predicting student outcomes (Pass/Fail) early on. By analyzing key factors such as study hours, attendance, and previous scores, educators and students can identify risks and take proactive measures to improve academic performance.

## 3. Dataset Description
The dataset used in this project is synthetically generated to mimic real-world student data. It contains 1,000 records with the following features:
- **Study_Hours:** Number of hours the student studies per day (0-15).
- **Attendance:** Percentage of classes attended by the student (0-100%).
- **Previous_Score:** The student's score in previous exams (0-100%).
- **Sleep_Hours:** Average sleep hours per night (4-12).
- **Extracurricular:** Whether the student participates in extracurricular activities (1=Yes, 0=No).
- **Pass (Target Variable):** Binary classification (1=Pass, 0=Fail).

**Data Quality:** To simulate real-world data imperfections and fulfill the requirement of handling missing data, approximately 5% of values in the `Study_Hours`, `Attendance`, and `Previous_Score` columns were intentionally left missing (NaN).

## 4. Methodology
1. **Data Generation/Loading:** The data is loaded into a Pandas DataFrame upon starting the app. If the dataset does not exist, a script generates it automatically.
2. **Data Preprocessing (Handling Missing Values):** 
   - Missing values were imputed using the `SimpleImputer` class from Scikit-Learn. The strategy used was **mean** imputation to replace missing data with the average of the respective column. The app displays a warning message when missing values are detected and handled.
3. **Data Splitting:** The data was split into training (80%) and testing (20%) sets to ensure robust evaluation.
4. **Model Training:** A machine learning classifier was trained on the preprocessed training set.
5. **UI Integration:** A Streamlit interface was built to interact with the model, offering localization (English, Arabic, French) and custom warning messages for risky inputs.

## 5. Model Used
The model implemented for this classification task is the **Random Forest Classifier**.
- **Reason for Selection:** Random Forests are highly robust against overfitting, can handle non-linear relationships well, and do not require extensive feature scaling. It performs excellently on tabular classification datasets.

## 6. Results
- **Evaluation Metric:** Accuracy was used to evaluate the model performance.
- **Model Accuracy:** The Random Forest model achieved an accuracy of approximately **~95%** on the testing dataset.
- **Real-time Prediction:** The Streamlit app successfully predicts pass/fail outcomes dynamically based on new user input via interactive sliders.

## 7. Challenges
- **Missing Data Handling:** Deciding on the best imputation strategy. Mean imputation was chosen for simplicity and speed, though advanced methods like KNN Imputer could be used for higher precision.
- **Localization & UI:** Implementing right-to-left (RTL) text rendering for the Arabic language in Streamlit required custom CSS injection. Designing an intuitive UI to present warnings dynamically based on slider values also required careful state management.

## 8. Future Improvement
- **Integration of More Features:** Incorporating socio-economic status, parental education, and mental health metrics could improve model generalizability and real-world usefulness.
- **Advanced Modeling:** Exploring Gradient Boosting frameworks (e.g., XGBoost, LightGBM) for potentially higher accuracy and faster inference.
- **Explainability:** Adding SHAP (SHapley Additive exPlanations) values to the UI to explain *why* the model made a specific prediction for a student, giving them actionable feedback rather than just a Pass/Fail output.
