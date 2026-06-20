import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from fpdf import FPDF

st.set_page_config(
    page_title="Advanced Customer Segmentation",
    layout="wide"
)

st.title("🧠 Advanced Customer Segmentation Dashboard")

uploaded_file = st.file_uploader(
    "Upload Customer Dataset",
    type=["csv"]
)

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    #################################
    # RFM ANALYSIS
    #################################

    st.header("RFM Analysis")

    rfm = df[
        ["Recency",
         "Frequency",
         "Monetary"]
    ]

    scaler = StandardScaler()

    scaled_rfm = scaler.fit_transform(rfm)

    #################################
    # ELBOW METHOD
    #################################

    st.header("Elbow Method")

    inertia = []

    for k in range(1,11):

        km = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        km.fit(scaled_rfm)

        inertia.append(km.inertia_)

    elbow_df = pd.DataFrame({
        "Clusters": range(1,11),
        "Inertia": inertia
    })

    fig_elbow = px.line(
        elbow_df,
        x="Clusters",
        y="Inertia",
        markers=True
    )

    st.plotly_chart(
        fig_elbow,
        use_container_width=True
    )

    #################################
    # CLUSTERING
    #################################

    n_clusters = st.slider(
        "Choose Number of Clusters",
        2,
        10,
        5
    )

    model = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    df["Cluster"] = model.fit_predict(
        scaled_rfm
    )

    #################################
    # PCA VISUALIZATION
    #################################

    st.header("PCA Cluster Visualization")

    pca = PCA(n_components=2)

    pca_components = pca.fit_transform(
        scaled_rfm
    )

    pca_df = pd.DataFrame(
        pca_components,
        columns=["PC1","PC2"]
    )

    pca_df["Cluster"] = df["Cluster"]

    fig = px.scatter(
        pca_df,
        x="PC1",
        y="PC2",
        color="Cluster",
        title="Customer Segments"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    #################################
    # CUSTOMER LIFETIME VALUE
    #################################

    st.header("Customer Lifetime Value")

    df["CLV"] = (
        df["Frequency"] *
        df["Monetary"]
    )

    avg_clv = round(
        df["CLV"].mean(),
        2
    )

    st.metric(
        "Average CLV",
        f"₹{avg_clv:,.2f}"
    )

    #################################
    # CLUSTER SUMMARY
    #################################

    st.header("Cluster Summary")

    summary = df.groupby(
        "Cluster"
    ).agg({
        "AnnualIncome":"mean",
        "SpendingScore":"mean",
        "Frequency":"mean",
        "Monetary":"mean",
        "CLV":"mean"
    }).round(2)

    st.dataframe(summary)

    #################################
    # BUSINESS INSIGHTS
    #################################

    st.header("Business Insights")

    top_cluster = summary["CLV"].idxmax()

    st.success(
        f"Cluster {top_cluster} "
        f"contains highest-value customers."
    )

    #################################
    # EXPORT EXCEL
    #################################

    excel_file = "customer_segments.xlsx"

    df.to_excel(
        excel_file,
        index=False
    )

    with open(
        excel_file,
        "rb"
    ) as file:

        st.download_button(
            label="📥 Download Excel Report",
            data=file,
            file_name=excel_file
        )

    #################################
    # PDF REPORT
    #################################

    pdf = FPDF()

    pdf.add_page()

    pdf.set_font(
        "Arial",
        size=14
    )

    pdf.cell(
        200,
        10,
        txt="Customer Segmentation Report",
        ln=True
    )

    pdf.cell(
        200,
        10,
        txt=f"Average CLV: {avg_clv}",
        ln=True
    )

    pdf.output(
        "segmentation_report.pdf"
    )

    with open(
        "segmentation_report.pdf",
        "rb"
    ) as file:

        st.download_button(
            label="📄 Download PDF Report",
            data=file,
            file_name="segmentation_report.pdf"
        )