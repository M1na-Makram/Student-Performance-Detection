# 🎓 Student Performance Prediction App

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Framework-FF4B4B)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-F7931E)

An interactive, AI-powered web application designed to predict whether a student will pass or fail based on their academic and personal features. By analyzing key factors such as study hours, attendance, and previous scores, educators and students can identify risks early and take proactive measures to improve academic performance.

## 🌟 Features

- **Real-Time Predictions**: Dynamically predicts student outcomes (Pass/Fail) based on user input via interactive sliders.
- **Multilingual Support**: Fully localized in English, Arabic (with complete Right-to-Left RTL text rendering), and French.
- **Smart Warnings**: Provides custom, dynamic warning messages for risky inputs (e.g., low attendance or insufficient study hours).
- **Robust Machine Learning**: Powered by a Random Forest Classifier achieving ~95% accuracy.
- **Automated Data Handling**: Automatically handles missing dataset values using Scikit-Learn's `SimpleImputer` (Mean Imputation strategy) and displays transparent warnings when missing data is detected.

## 🛠️ Technologies Used

- **Language**: Python
- **UI Framework**: Streamlit
- **Machine Learning**: Scikit-Learn (Random Forest Classifier)
- **Data Manipulation**: Pandas, NumPy
- **Styling**: Custom CSS (for Arabic RTL support and dynamic UI elements)

## 📊 Dataset

The model is trained on a synthetically generated dataset of 1,000 records, simulating real-world imperfections (including 5% intentionally missing data). Features include:
- `Study_Hours`: Hours studied per day (0-15)
- `Attendance`: Percentage of classes attended (0-100%)
- `Previous_Score`: Score in previous exams (0-100%)
- `Sleep_Hours`: Average sleep hours per night (4-12)
- `Extracurricular`: Participation in extracurricular activities (Yes/No)
- `Pass`: Target variable (1=Pass, 0=Fail)

## 🚀 Installation & Usage

1. **Clone the repository**:
   ```bash
   git clone https://github.com/M1na-Makram/Student-Performance-Detection.git
   cd Student-Performance-Detection
   ```

2. **Install dependencies**:
   ```bash
   pip install streamlit pandas numpy scikit-learn
   ```

3. **Run the application**:
   You can either run the provided batch script:
   ```bash
   run.bat
   ```
   Or run it directly via Streamlit:
   ```bash
   streamlit run app.py
   ```

## 📁 Project Structure

- `app.py`: The main Streamlit application script containing the UI and inference logic.
- `generate_data.py`: Script to synthetically generate the student dataset.
- `student_data.csv`: The generated dataset used for training the model.
- `run.bat`: A quick-start batch file to launch the Streamlit app on Windows.
- `Report.md`: Comprehensive project report detailing methodology, model selection, and results.
- `Presentation.md`: Outline for project presentation.

## 🔮 Future Improvements

- Integrate more socio-economic and mental health features for better generalization.
- Explore advanced Gradient Boosting models like XGBoost or LightGBM.
- Add SHAP (SHapley Additive exPlanations) values to provide actionable feedback explaining *why* the model made a specific prediction.
