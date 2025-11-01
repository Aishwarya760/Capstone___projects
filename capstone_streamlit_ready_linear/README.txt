Capstone Streamlit App — Linear Regression (ready-to-run)

Files included:
- app.py : Streamlit application that trains a linear regression pipeline from the CSV.
- requirements.txt : Python packages required.
- manufacturing_dataset_1000_samples.csv : Sample dataset (included if present).
- Capstone Project 1 Details.docx : Project description (included if present).

How to run locally:
1. (Optional) Create virtual environment:
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate

2. Install requirements:
   pip install -r requirements.txt

3. Run the app:
   streamlit run app.py

Notes:
- The app trains the model when you click "Train model" in the sidebar.
- If you don't upload a CSV via the UI, the app will attempt to load manufacturing_dataset_1000_samples.csv from the same folder.
- After training you can download the trained pipeline as a joblib .pkl file.

If you want additional features (model comparison, Dockerfile, FastAPI endpoint), ask me and I will add them.
