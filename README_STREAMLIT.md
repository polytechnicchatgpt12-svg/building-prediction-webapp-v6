# Building Project Prediction Web App - V4 Real Logic

This package contains one clean Streamlit web app using the original uploaded Python prediction engine.

## Files
- app.py - Streamlit interface and PDF report generator
- building_project_predictor.py - original ML prediction logic
- D_Building_2000_prediction_dataset.xlsx - workbook used by the model
- requirements.txt - Streamlit deployment dependencies
- app_logo.png and university_logo.png - branding used in the web app and PDF report

## How to deploy
1. Create a new GitHub repository.
2. Extract this zip file.
3. Upload the extracted files, not the zip file itself.
4. In Streamlit Community Cloud, deploy using `app.py` as the main file.
5. If an old app is still visible, reboot the app and press Ctrl+F5 in the browser.

## Important
This version does not use demo formulas. It loads `BuildingPredictor`, trains on the workbook, and calls `system.predict(raw_df)` for every new project.
