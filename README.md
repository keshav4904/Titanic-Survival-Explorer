# Titanic survival explorer

Change ticket class, recorded sex, age and fare to see the estimated survival probability for a fictional passenger. The project bundles a trained decision tree, a Streamlit interface, and a standalone browser version.

## Open the app

Double-click explorer.html for an offline interactive version. The HTML includes the split rules and leaf probabilities exported from the saved tree.

For Streamlit, extract the ZIP and run these commands in its folder with Python 3.12:

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

The Streamlit app caches model.joblib and builds a one-row table in training feature order. Press Predict survival after changing the inputs. Rebuild the bundled model with python model_tools.py.

## Model and interpretation

This reproduces the Project 4 depth-4 decision tree (seed 42) using the [Seaborn Titanic data](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv). Of 891 records, 714 have all required values. The stratified split gives 571 training and 143 test records. The tree classified 114 test passengers correctly (79.7% accuracy), compared with a 59.4% majority-class baseline.

The displayed probability is the observed survival fraction in the training leaf for the chosen profile. Estimates can change abruptly at a split and small leaves can yield extreme values. Missing ages exclude 177 passengers. Use the app as a historical learning exercise.

## Hosting

For Streamlit Community Cloud, place the extracted project at the repository root, choose app.py as the entry point and use Python 3.12. A public deployment requires a separate sharing decision.
