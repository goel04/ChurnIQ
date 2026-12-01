# ChurnIQ
Academic customer churn prediction prototype using IBM sample data.

## Deploy
1. Extract this ZIP and upload its files to the root of a new GitHub repository.
2. Open https://share.streamlit.io/ and sign in; create an app from the repository.
3. Select app.py as the entry point and Python 3.12 in advanced settings if available.
4. Deploy. No API keys or dataset are required for inference.

## Run locally
Use Python 3.12 in a virtual environment.
```
pip install -r requirements.txt
streamlit run app.py
```

The fitted pipeline includes preprocessing. Logistic Regression was selected using 3-fold training CV F1. Test scores are in model_metadata.json. The app uses a 0.5 threshold. Use fictional data only. Not for real production decisions. The model was trained and reloaded successfully, but the Streamlit interface was not executed in the authoring environment because Streamlit was not installed there.
