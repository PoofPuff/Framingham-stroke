# Framingham Phase 2 – Stroke prediction

Research question: *Are lifestyle factors or biomarkers or a combination better in predicting stroke?*

This repository contains our Phase 2 notebook and a Streamlit app with three pages:

1. **Cohort summary** – descriptive tables and plots of the final clean data (period 1, no previous stroke, 4402 patients)
2. **Interactive plots** – choose a variable, a group, a plot type and an age range
3. **Stroke prediction** – fill in your own values and get a score from the final model (tuned, balanced Logistic Regression on the biomarker feature set)

## Run the app locally

```
pip install -r requirements.txt
streamlit run app.py
```

The data is loaded directly from the course GitHub link, so no data file is needed.

Note: this is a study project, not a clinical tool.
