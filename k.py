import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import rbf_kernel

# ---------------------------------------
# Custom ratio functions
# ---------------------------------------
def ratio_of_columns(X):
    return X[:, [0]] / X[:, [1]]

def ratio_of_columns_name(transformer, feature_names_in):
    return ["ratio"]

def ratio_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(ratio_of_columns, feature_names_out=ratio_of_columns_name),
        StandardScaler()
    )

# ---------------------------------------
# Predefined pipelines
# ---------------------------------------
heavy_tail_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    FunctionTransformer(np.log, feature_names_out="one-to-one"),
    StandardScaler()
)

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder())
])

rbf_transformer = FunctionTransformer(
    rbf_kernel,
    feature_names_out="one-to-one",
    kw_args={"Y": [[35.0]], "gamma": 0.1}
)

default_numeric_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler()
)

# ---------------------------------------
# Streamlit UI
# ---------------------------------------
st.title("Interactive ML Transformer Builder (Streamlit)")
st.write("Upload a CSV file and choose the transformations you want.")

uploaded = st.file_uploader("Upload CSV", type=["csv"])

if uploaded:
    df = pd.read_csv(uploaded)
    st.write("### Dataset Preview")
    st.dataframe(df.head())

    # ---------------------------------------
    # Histogram Viewer
    # ---------------------------------------
    st.write("## Histogram Viewer (Column Distributions)")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    selected_hist_cols = st.multiselect(
        "Select numeric columns to plot histograms",
        numeric_cols
    )

    if selected_hist_cols:
        for col in selected_hist_cols:
            fig, ax = plt.subplots()
            ax.hist(df[col].dropna(), bins=30)
            ax.set_title(f"Histogram of {col}")
            ax.set_xlabel(col)
            ax.set_ylabel("Frequency")
            st.pyplot(fig)

    st.write("---")
    st.write("## Configure Transformers")

    transformers = []

    # Ratio transform
    st.write("### Ratio Transformer")
    if st.checkbox("Enable ratio transformer"):
        cols = st.multiselect(
            "Select exactly TWO columns",
            df.columns.tolist(),
            max_selections=2
        )
        if len(cols) == 2:
            transformers.append((
                f"ratio_{cols[0]}_{cols[1]}",
                ratio_pipeline(),
                list(cols)
            ))

    # Heavy-tail (log)
    st.write("### Log Transform (heavy-tail)")
    if st.checkbox("Enable log transform"):
        log_cols = st.multiselect(
            "Columns for log transformation",
            df.columns.tolist()
        )
        if log_cols:
            transformers.append(("log", heavy_tail_pipeline, log_cols))

    # RBF Kernel
    st.write("### RBF Kernel Transform")
    if st.checkbox("Enable RBF Kernel"):
        rbf_col = st.selectbox("Column for RBF", df.columns.tolist())
        transformers.append(("rbf", rbf_transformer, [rbf_col]))

    # Categorical OHE
    st.write("### Categorical One-Hot Encoding")
    if st.checkbox("Enable OHE"):
        cat_col = st.selectbox("Categorical column", df.columns.tolist())
        transformers.append(("cat", categorical_pipeline, [cat_col]))

    st.write("---")

    if st.button("Run Transformations"):
        st.write("### Transforming...")

        col_trans = ColumnTransformer(
            transformers=transformers,
            remainder=default_numeric_pipeline
        )

        transformed = col_trans.fit_transform(df)

        st.write("### Output Shape")
        st.write(transformed.shape)

        out_df = pd.DataFrame(transformed)

        st.write("### Preview Output")
        st.dataframe(out_df.head())

        csv = out_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Transformed CSV",
            csv,
            "transformed_output.csv"
        )
