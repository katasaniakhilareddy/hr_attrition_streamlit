import re

import pandas as pd
import streamlit as st

from model import train

st.set_page_config(page_title="Employee attrition check", layout="wide")
load = st.cache_resource(train)
model, data, scores = load()

st.title("Employee attrition check")
st.write("Boxes start with typical values. Change what you need, then predict.")

with st.form("employee"):
    columns = st.columns(3)
    row = {}
    for i, name in enumerate(data.columns):
        label = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
        values = data[name]
        with columns[i % 3]:
            if pd.api.types.is_numeric_dtype(values):
                row[name] = st.number_input(label, min_value=0, value=int(values.median()), step=1,
                                            help=f"Training data: {values.min()} to {values.max()}")
            else:
                options = sorted(values.unique())
                row[name] = st.selectbox(label, options, index=options.index(values.mode()[0]))
    submitted = st.form_submit_button("Predict attrition")

if submitted:
    chance = model.predict_proba(pd.DataFrame([row]))[0][1]
    if chance >= 0.5:
        st.error(f"Likely to leave. Estimated chance of leaving: {chance:.1%}")
    else:
        st.success(f"Likely to stay. Estimated chance of leaving: {chance:.1%}")

with st.expander("How reliable is this model?"):
    st.write(f"Test accuracy: {scores['accuracy']:.1%}")
    st.write(f"Accuracy if it always predicted 'stays': {scores['baseline']:.1%}")
    st.write(f"Share of actual leavers it catches: {scores['recall']:.1%}")
    st.caption("Learning project only. Do not use it to make decisions about real employees.")
