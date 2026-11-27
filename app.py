from pathlib import Path
import joblib
import streamlit as st
from model_tools import predict

st.set_page_config(page_title="Titanic survival explorer", page_icon="⚓")
st.title("Titanic survival explorer")
st.write("Choose a historical passenger profile to explore the decision tree’s estimate.")

@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).with_name("model.joblib"))

ticket = st.selectbox("Ticket class", [1, 2, 3], index=2)
sex = st.radio("Recorded sex", ["female", "male"], horizontal=True)
age = st.slider("Age (years)", 0.0, 80.0, 30.0, .5)
fare = st.slider("Fare (pounds)", 0.0, 513.0, 30.0, .5)
if st.button("Predict survival", type="primary"):
    try:
        model = load_model()
    except FileNotFoundError:
        st.error("The saved tree is missing. Run python model_tools.py to rebuild it.")
        st.stop()
    except Exception:
        st.error("The saved tree could not be loaded. Install the listed dependencies and rebuild it with python model_tools.py.")
        st.stop()
    try:
        chance = predict(model, ticket, sex, age, fare)
    except (ValueError, TypeError):
        st.error("Check the class, recorded sex, age and fare, then try again.")
    else:
        st.metric("Estimated survival probability", f"{chance:.1%}")
        st.caption("This is the share of survivors among training passengers who reached the same leaf of the tree.")
st.caption("Educational simulation using historical Titanic records. The depth-4 tree learned from 571 complete passenger records and scored 79.7% accuracy on 143 held-out passengers. Use fictional profiles.")
