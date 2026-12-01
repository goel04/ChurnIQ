import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title='ChurnIQ', page_icon='📊', layout='wide')

@st.cache_resource
def load_model():
    return joblib.load(BASE / 'model.pkl')

model = load_model()
meta = json.loads((BASE / 'model_metadata.json').read_text())
fields = meta['features']
options = meta['categorical_options']
defaults = meta['numeric_defaults']

st.title('ChurnIQ')
st.caption('Customer retention intelligence | Academic ML prototype')
st.info('Use fictional or public sample customer data only. Scores are estimates, not guarantees. No automatic customer decisions.')
page = st.sidebar.radio('Workspace', ['Customer prediction', 'Bulk prediction', 'Model performance'])

def predict(data):
    scores = model.predict_proba(data[fields])[:, 1]
    result = data.copy()
    result['ChurnProbability'] = scores.round(4)
    result['ChurnPrediction'] = ['Yes' if p >= .5 else 'No' for p in scores]
    return result

if page == 'Customer prediction':
    st.subheader('Enter customer information')
    with st.form('customer'):
        columns = st.columns(3)
        row = {}
        for i, name in enumerate(fields):
            with columns[i % 3]:
                if name in options:
                    row[name] = st.selectbox(name, options[name])
                elif name == 'tenure':
                    row[name] = st.number_input('Tenure (months)', min_value=0, max_value=72, value=int(defaults[name]))
                else:
                    row[name] = st.number_input(name+' ($)', min_value=0.0, value=defaults[name], step=1.0)
        submitted = st.form_submit_button('Predict churn risk')
    if submitted:
        if row['tenure']==0 and row['TotalCharges']!=0:
            st.error('For zero tenure, enter zero total charges.')
        else:
            score = float(model.predict_proba(pd.DataFrame([row], columns=fields))[0, 1])
            left, right = st.columns(2)
            left.metric('Estimated churn probability', f'{score:.1%}')
            right.metric('Prediction at 50% threshold', 'Churn' if score >= .5 else 'Retained')
            st.progress(score)
            st.subheader('Suggested retention action')
            st.write('Prioritize a human-led service review and consider relevant retention offers.' if score >= .5 else 'Continue regular service engagement; this score does not rule out churn.')
            st.caption('Suggested actions are business rules, not learned causal recommendations.')
            st.caption('Enter a consistent customer profile: phone, internet and related service choices should agree.')
elif page == 'Bulk prediction':
    st.subheader('Score multiple customers')
    template = pd.DataFrame([{k: options[k][0] if k in options else defaults[k] for k in fields}], columns=fields)
    st.download_button('Download input template', template.to_csv(index=False), 'customer_template.csv', 'text/csv')
    upload = st.file_uploader('Upload a sample CSV with all model input columns', type='csv')
    if upload is not None:
        try:
            data = pd.read_csv(upload)
            missing = set(fields) - set(data.columns)
            if missing:
                raise ValueError('Missing columns: '+', '.join(sorted(missing)))
            data = data[fields].copy()
            if data.empty:
                raise ValueError('CSV has no records.')
            for key in defaults:
                data[key] = pd.to_numeric(data[key], errors='raise')
                if data[key].isna().any() or (data[key] < 0).any() or (data[key] == float('inf')).any():
                    raise ValueError('Invalid numeric value in '+key)
            if ((data.tenure > 72) | (data.tenure % 1 != 0)).any():
                raise ValueError('Tenure must be a whole number from 0 to 72.')
            if ((data.tenure == 0) & (data.TotalCharges != 0)).any():
                raise ValueError('Zero-tenure rows must have zero total charges.')
            for key, allowed in options.items():
                if not data[key].isin(allowed).all():
                    raise ValueError('Invalid or missing category in '+key)
            output = predict(data).sort_values('ChurnProbability', ascending=False)
            st.metric('Customers flagged at 50% threshold', int((output.ChurnPrediction == 'Yes').sum()))
            st.dataframe(output, use_container_width=True)
            st.download_button('Download predictions', output.to_csv(index=False), 'churn_predictions.csv', 'text/csv')
        except Exception as e:
            st.error(str(e))
else:
    st.subheader('Held-out test performance')
    st.write('Selected using training cross-validation F1:', meta['selected_model'])
    metrics = pd.DataFrame(meta['metrics']).set_index('Model')
    st.dataframe(metrics.round(4), use_container_width=True)
    st.bar_chart(metrics[['Accuracy','Recall','F1','ROC-AUC']])
    st.subheader('Global feature importance')
    importance = pd.read_csv(BASE / 'feature_importance.csv', index_col=0)
    st.bar_chart(importance.head(10))
    st.caption('Permutation importance measures predictive usefulness, not causation.')
    st.subheader('Preliminary fairness audit')
    st.dataframe(pd.read_csv(BASE / 'fairness_audit.csv').round(4), use_container_width=True)
    st.caption('Differences in group outcomes require review. This is not a complete fairness audit.')
