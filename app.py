
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
import plotly.graph_objects as go

# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Sentinel | Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "models",
    "fraud_detection_model.pkl"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()
FEATURES = list(model.feature_names_in_)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #080F1E;
    color: #E5EDF8;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #101B2D;
    border-right: 1px solid #20334D;
}

[data-testid="stSidebar"] * {
    color: #DCE7F5;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #F1F6FF;
    letter-spacing: -1px;
}

.subtitle {
    color: #91A4BD;
    font-size: 14px;
    margin-top: -12px;
}

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #EAF2FF;
    margin-top: 25px;
    margin-bottom: 15px;
}

.metric-card {
    background: linear-gradient(135deg, #142640, #102035);
    border: 1px solid #263E5C;
    border-radius: 16px;
    padding: 22px;
    min-height: 125px;
}

.metric-label {
    color: #9DB0C9;
    font-size: 13px;
    font-weight: 500;
}

.metric-value {
    color: #F3F7FF;
    font-size: 29px;
    font-weight: 800;
    margin-top: 9px;
}

.metric-caption {
    color: #8FA4BE;
    font-size: 12px;
    margin-top: 5px;
}

.info-card {
    background: #111F33;
    border: 1px solid #263C59;
    padding: 20px;
    border-radius: 15px;
    min-height: 130px;
}

.info-card h3 {
    color: #55C8FF;
    font-size: 17px;
}

.info-card p {
    color: #A9BBD1;
    font-size: 13px;
    line-height: 1.7;
}

.status-online {
    color: #38D9A9;
    font-size: 12px;
    font-weight: 600;
}

div.stButton > button {
    background: linear-gradient(90deg, #1677E8, #00A8CF);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    padding: 10px 20px;
}

div.stButton > button:hover {
    border: 1px solid #61D6FF;
    color: white;
}

div[data-testid="stForm"] {
    background: #111F33;
    border: 1px solid #263C59;
    border-radius: 15px;
    padding: 22px;
}

div[data-testid="stFileUploader"] {
    background: #111F33;
    border: 1px dashed #3C648A;
    border-radius: 13px;
    padding: 15px;
}

div[data-testid="stMetric"] {
    background: #142640;
    border: 1px solid #263E5C;
    padding: 15px;
    border-radius: 12px;
}

hr {
    border-color: #263C59;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# REUSABLE COMPONENTS
# ==========================================

def metric_card(label, value, caption, icon):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{icon} &nbsp; {label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-caption">{caption}</div>
    </div>
    """, unsafe_allow_html=True)


def heading(title, subtitle):
    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<div class="subtitle">{subtitle}</div>',
        unsafe_allow_html=True
    )


def get_chart_layout():
    return dict(
        paper_bgcolor="#111F33",
        plot_bgcolor="#111F33",
        font=dict(color="#DCE7F5"),
        margin=dict(l=25, r=25, t=55, b=25),
        legend=dict(
            orientation="h",
            y=-0.2
        )
    )


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("""
    <div style="padding:12px 0 25px 0;">
        <div style="font-size:30px;">🛡️</div>
        <div style="font-size:21px;font-weight:800;color:#FFFFFF;">
            SENTINEL
        </div>
        <div style="font-size:10px;letter-spacing:2px;color:#55C8FF;">
            FRAUD INTELLIGENCE
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "MAIN MENU",
        [
            "🏠  Overview",
            "📊  Batch Analysis",
            "🔍  Single Transaction",
            "📈  Model Insights"
        ],
        label_visibility="visible"
    )

    st.markdown("---")

    st.markdown("""
    <div style="background:#172A40;padding:15px;border-radius:12px;">
        <div class="status-online">● SYSTEM READY</div>
        <p style="font-size:12px;color:#9DB0C9;margin-top:8px;">
            Random Forest Engine<br>
            Fraud Classification
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="margin-top:35px;color:#8298B2;font-size:11px;">
        SENTINEL v1.0<br>
        Machine Learning Project
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# OVERVIEW
# ==========================================

if page == "🏠  Overview":

    heading(
        "Fraud Intelligence Dashboard",
        "Monitor, analyze and identify suspicious credit card transactions."
    )

    st.markdown("<br>", unsafe_allow_html=True)

    if "batch_results" in st.session_state:

        results = st.session_state["batch_results"]

        total = len(results)
        fraud = int((results["Prediction"] == 1).sum())
        legitimate = total - fraud

        fraud_rate = fraud / total * 100 if total else 0

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card(
                "Total Transactions",
                f"{total:,}",
                "Transactions analyzed",
                "💳"
            )

        with c2:
            metric_card(
                "Fraud Detected",
                f"{fraud:,}",
                "Flagged transactions",
                "🚨"
            )

        with c3:
            metric_card(
                "Legitimate",
                f"{legitimate:,}",
                "Normal transactions",
                "✓"
            )

        with c4:
            metric_card(
                "Fraud Rate",
                f"{fraud_rate:.3f}%",
                "Predicted fraud percentage",
                "📉"
            )

        st.markdown(
            '<div class="section-title">Transaction Analytics</div>',
            unsafe_allow_html=True
        )

        left, right = st.columns(2)

        with left:

            fig = go.Figure(data=[
                go.Pie(
                    labels=["Legitimate", "Fraudulent"],
                    values=[legitimate, fraud],
                    hole=0.68,
                    marker=dict(
                        colors=["#1677E8", "#FF5364"]
                    ),
                    textinfo="label+percent"
                )
            ])

            fig.update_layout(
                **get_chart_layout(),
                title="Transaction Distribution",
                showlegend=False
            )

            st.plotly_chart(fig, use_container_width=True)

        with right:

            fig = go.Figure()

            fig.add_trace(go.Bar(
                x=["Legitimate", "Fraudulent"],
                y=[legitimate, fraud],
                marker_color=["#1677E8", "#FF5364"]
            ))

            fig.update_layout(
                **get_chart_layout(),
                title="Transaction Classification",
                yaxis_title="Number of Transactions"
            )

            st.plotly_chart(fig, use_container_width=True)

        st.markdown(
            '<div class="section-title">Recent Predictions</div>',
            unsafe_allow_html=True
        )

        st.dataframe(
            results.tail(10).iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.markdown("<br>", unsafe_allow_html=True)

        st.info(
            "Upload a transaction dataset in Batch Analysis to populate your dashboard."
        )

        c1, c2 = st.columns(2)

        with c1:
            st.markdown("""
            <div class="info-card">
                <h3>📊 Batch Analysis</h3>
                <p>Analyze thousands of credit card transactions
                and identify suspicious activity automatically.</p>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            st.markdown("""
            <div class="info-card">
                <h3>🔍 Single Transaction</h3>
                <p>Evaluate individual transactions using
                your trained machine learning model.</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Detection Engine</div>',
        unsafe_allow_html=True
    )

    a, b, c = st.columns(3)

    a.markdown("""
    <div class="info-card">
        <h3>🌲 Random Forest</h3>
        <p>Ensemble machine learning classification algorithm.</p>
    </div>
    """, unsafe_allow_html=True)

    b.markdown("""
    <div class="info-card">
        <h3>⚡ Fast Prediction</h3>
        <p>Automated inference for individual and batch transactions.</p>
    </div>
    """, unsafe_allow_html=True)

    c.markdown("""
    <div class="info-card">
        <h3>📈 Analytics</h3>
        <p>Transaction statistics and fraud probability analysis.</p>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# BATCH ANALYSIS
# ==========================================

elif page == "📊  Batch Analysis":

    heading(
        "Batch Transaction Analysis",
        "Upload transaction data and detect potential fraudulent activity."
    )

    st.markdown("<br>", unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload your transaction CSV",
        type=["csv"]
    )

    threshold = st.slider(
        "Fraud Detection Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05
    )

    if uploaded_file:

        try:

            data = pd.read_csv(uploaded_file)

            missing = [f for f in FEATURES if f not in data.columns]

            if missing:
                st.error(f"Missing columns: {missing}")

            elif data[FEATURES].isnull().any().any():
                st.error("Missing feature values detected.")

            elif not np.isfinite(
                data[FEATURES].to_numpy(dtype=float)
            ).all():
                st.error("Invalid or infinite feature values detected.")

            else:

                st.markdown(
                    '<div class="section-title">Dataset Preview</div>',
                    unsafe_allow_html=True
                )

                st.caption(
                    f"{len(data):,} transactions | {len(FEATURES)} features"
                )

                st.dataframe(
                    data.head(8),
                    use_container_width=True
                )

                if st.button(
                    "⚡ Analyze Transactions",
                    use_container_width=True
                ):

                    with st.spinner("Analyzing transactions..."):

                        X = data[FEATURES].copy()

                        probabilities = model.predict_proba(X)[:, 1]

                        predictions = (
                            probabilities >= threshold
                        ).astype(int)

                        results = data.copy()

                        results["Prediction"] = predictions
                        results["Fraud Probability"] = probabilities
                        results["Status"] = np.where(
                            predictions == 1,
                            "Fraudulent",
                            "Legitimate"
                        )

                        st.session_state["batch_results"] = results

                if "batch_results" in st.session_state:

                    results = st.session_state["batch_results"]

                    # Only show current uploaded dataset results
                    if len(results) == len(data):

                        total = len(results)
                        fraud = int(
                            (results["Prediction"] == 1).sum()
                        )
                        legitimate = total - fraud

                        st.markdown("---")

                        st.markdown(
                            '<div class="section-title">Analysis Results</div>',
                            unsafe_allow_html=True
                        )

                        a, b, c = st.columns(3)

                        with a:
                            metric_card(
                                "Total Analyzed",
                                f"{total:,}",
                                "Transactions",
                                "📁"
                            )

                        with b:
                            metric_card(
                                "Fraud Detected",
                                f"{fraud:,}",
                                "Suspicious transactions",
                                "🚨"
                            )

                        with c:
                            metric_card(
                                "Legitimate",
                                f"{legitimate:,}",
                                "Normal transactions",
                                "✓"
                            )

                        fig = px.pie(
                            names=["Legitimate", "Fraudulent"],
                            values=[legitimate, fraud],
                            hole=0.6,
                            color_discrete_sequence=[
                                "#1677E8",
                                "#FF5364"
                            ],
                            title="Transaction Distribution"
                        )

                        fig.update_layout(**get_chart_layout())

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                        st.dataframe(
                            results,
                            use_container_width=True
                        )

                        csv = results.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            "📥 Download Analysis Report",
                            csv,
                            "fraud_analysis_report.csv",
                            "text/csv",
                            use_container_width=True
                        )

        except Exception as e:
            st.error(f"Analysis failed: {e}")


# ==========================================
# SINGLE TRANSACTION
# ==========================================

elif page == "🔍  Single Transaction":

    heading(
        "Individual Transaction Screening",
        "Evaluate a transaction using the trained fraud detection model."
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.info(
        "V1–V28 represent anonymized PCA features. "
        "They are not actual cardholder details."
    )

    with st.form("fraud_form"):

        st.markdown("### Transaction Information")

        a, b = st.columns(2)

        with a:
            time = st.number_input(
                "Transaction Time",
                min_value=0.0,
                value=0.0
            )

        with b:
            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=100.0
            )

        st.markdown("---")

        st.markdown("### PCA Components")

        values = {}

        cols = st.columns(4)

        for i in range(1, 29):

            with cols[(i - 1) % 4]:

                values[f"V{i}"] = st.number_input(
                    f"V{i}",
                    value=0.0,
                    format="%.6f",
                    key=f"feature_{i}"
                )

        st.markdown("---")

        threshold = st.slider(
            "Detection Threshold",
            0.05,
            0.95,
            0.50,
            0.05,
            key="single_threshold"
        )

        submitted = st.form_submit_button(
            "🔍 Analyze Transaction",
            use_container_width=True
        )

    if submitted:

        input_data = {
            "Time": time,
            "Amount": amount,
            **values
        }

        X = pd.DataFrame([input_data])[FEATURES]

        probability = model.predict_proba(X)[0, 1]

        prediction = int(probability >= threshold)

        st.markdown("---")

        st.markdown("### Screening Result")

        a, b = st.columns(2)

        with a:

            st.metric(
                "Fraud Probability",
                f"{probability * 100:.2f}%"
            )

            st.progress(float(probability))

        with b:

            if prediction == 1:

                st.error("🚨 Potential Fraud Detected")

            else:

                st.success("✓ Classified as Legitimate")

        st.caption(
            "A model prediction is not a confirmed fraud determination."
        )


# ==========================================
# MODEL INSIGHTS
# ==========================================

elif page == "📈  Model Insights":

    heading(
        "Model Performance & Insights",
        "Understand the performance and behaviour of the fraud detection model."
    )

    st.markdown("<br>", unsafe_allow_html=True)

    a, b, c = st.columns(3)

    with a:
        metric_card(
            "Algorithm",
            "Random Forest",
            "Ensemble classifier",
            "🌲"
        )

    with b:
        metric_card(
            "Precision",
            "93.24%",
            "Previously measured test result",
            "🎯"
        )

    with c:
        metric_card(
            "Recall",
            "72.63%",
            "Previously measured test result",
            "🔎"
        )

    st.markdown("---")

    st.markdown("### Model Evaluation")

    evaluation = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "PR-AUC"
        ],
        "Score": [
            0.99945,
            0.93243,
            0.72632,
            0.81657,
            0.80728
        ]
    })

    fig = px.bar(
        evaluation,
        x="Metric",
        y="Score",
        text_auto=".3f",
        color="Score",
        color_continuous_scale="blues"
    )

    fig.update_layout(
        **get_chart_layout(),
        yaxis=dict(range=[0, 1.05]),
        coloraxis_showscale=False
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Feature Importance")

    importance_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "feature_importance.csv"
    )

    if os.path.exists(importance_path):

        importance = pd.read_csv(importance_path)

        top_features = importance.head(15)

        fig = px.bar(
            top_features.sort_values("Importance"),
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale="blues"
        )

        fig.update_layout(
            **get_chart_layout(),
            coloraxis_showscale=False,
            title="Top 15 Important Features"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.warning(
            "feature_importance.csv was not found in the project folder."
        )

    st.markdown("---")

    st.caption(
        "Evaluation figures are from the previously recorded experiment. "
        "They are not live measurements."
    )

