@echo off
echo ==============================================
echo Installing necessary python packages...
echo ==============================================
pip install streamlit pandas numpy scikit-learn

echo.
echo ==============================================
echo Starting the Student Performance Streamlit App
echo ==============================================
streamlit run app.py
pause
