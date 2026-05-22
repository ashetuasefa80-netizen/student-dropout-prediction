@echo off
echo ============================================
echo  Student Dropout Prediction System
echo  Madda Walabu University - 2026
echo ============================================
echo.

echo [1/3] Installing required libraries...
pip install pandas scikit-learn numpy matplotlib seaborn streamlit joblib --quiet
echo Done.
echo.

echo [2/3] Generating dataset and training model...
python generate_dataset.py
python model.py
echo Done.
echo.

echo [3/3] Launching web app...
echo Open your browser at: http://localhost:8501
echo Press Ctrl+C to stop the app.
echo.
streamlit run app.py
