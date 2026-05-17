# Student Performance Prediction
**A Machine Learning & Streamlit Application**

---

## 📌 1. Project Objective
- **Goal:** Predict if a student will Pass or Fail based on key metrics.
- **Why?** To identify at-risk students early and provide necessary interventions to improve graduation rates.
- **Key Deliverables:** 
  - Machine Learning Classifier
  - Interactive UI
  - Multilingual Support (English, Arabic, French)
  - Intelligent Real-time Warnings

---

## 📊 2. The Dataset
- **Size:** 1000 student records.
- **Features:** 
  - Study Hours (Daily)
  - Attendance Percentage
  - Previous Exam Scores
  - Sleep Hours
  - Extracurricular Activities
- **Data Imperfections:** Handled 5% missing data dynamically using Mean Imputation to represent real-world data collection flaws.

---

## 🛠️ 3. Methodology & Tech Stack
- **Language:** Python 3.x
- **Libraries:** Pandas, NumPy, Scikit-Learn
- **UI Framework:** Streamlit
- **Process:** 
  1. Data Preprocessing & Missing Value Imputation
  2. Train-Test Split (80% Train, 20% Test)
  3. Model Training
  4. Real-time inference via Web App

---

## 🤖 4. Model Used
**Random Forest Classifier**
- An ensemble learning method using multiple decision trees.
- **Why Random Forest?** 
  - Extremely high accuracy.
  - Less prone to overfitting compared to single decision trees.
  - Robust to noisy and incomplete data.

---

## 📈 5. Results & UI Features
- **Accuracy:** The model achieves ~95% accuracy on unseen test data.
- **UI Highlights:**
  - **Dynamic Predictions:** Sliders allow users to change inputs and predict outcomes instantly.
  - **Multilingual Support:** English, Arabic (with native RTL rendering), French.
  - **Smart Warnings:** Alerts users if inputs indicate high risk (e.g., Attendance < 60% or Study Hours < 2).

---

## 🚧 6. Challenges & 🚀 Future Work
**Challenges:**
- Designing realistic synthetic data with logical decision boundaries.
- Implementing correct RTL rendering in Streamlit for Arabic language support.

**Future Improvements:**
- Add Explainable AI (SHAP) to explain *why* a prediction was made.
- Include more qualitative personal and socio-economic features.
- Export results to PDF or CSV directly from the application.
