import streamlit as st
import os
import pandas as pd
import numpy as np
import sqlite3
import hashlib
import re
import random
import time
from datetime import datetime
import plotly.express as px

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense


def load_env():
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if not os.path.exists(env_path):
        return

    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.strip().startswith("#"):
                continue
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and value and key not in os.environ:
                os.environ[key] = value


load_env()

st.markdown("""
<style>

/* ===== SIDEBAR FULL DESIGN ===== */
section[data-testid="stSidebar"]{
    background: linear-gradient(180deg, #0f172a, #1e293b);
    border-right: 2px solid #38bdf8;
}

/* ===== SIDEBAR TITLES ===== */
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] label{
    color: white !important;
    font-weight: bold;
    font-family: "Times New Roman", serif;
}

/* ===== RADIO BUTTON MENU ===== */
div[role="radiogroup"] > label{

    background: linear-gradient(145deg, #1e3a8a, #2563eb);

    color: white !important;

    padding: 8px 12px;

    margin-bottom: 8px;

    border-radius: 10px;

    transition: all 0.25s ease;

    border: 1px solid rgba(255,255,255,0.12);

    font-size: 14px;

    font-weight: 600;

    min-height: 40px;

    display: flex;
    align-items: center;
}

/* ===== HOVER EFFECT ===== */
div[role="radiogroup"] > label:hover{

    background: linear-gradient(145deg, #2563eb, #38bdf8);

    transform: scale(1.02);

    border: 1px solid #38bdf8;
}

/* ===== ACTIVE / SELECTED ===== */
div[role="radiogroup"] label[data-baseweb="radio"]{

    background: linear-gradient(145deg, #0ea5e9, #2563eb) !important;

    border: 1px solid red;
}

/* ===== MAIN TITLE ===== */
.main-title{
    text-align: center;

    font-size: 42px;

    font-weight: bold;

    color: black;

    margin-bottom: 20px;

    font-family: "Times New Roman", serif;
}

/* ===== CYBER LOGO ===== */
.cyber-logo{
    display: flex;
    justify-content: center;

    margin-top: 10px;
    margin-bottom: 20px;
}

.cyber-logo img{
    width: 130px;

    animation: float 3s ease-in-out infinite;
}

/* ===== FLOAT ANIMATION ===== */
@keyframes float{

    0%{
        transform: translateY(0px);
    }

    50%{
        transform: translateY(-8px);
    }

    100%{
        transform: translateY(0px);
    }
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# AUTH PAGE BACKGROUNDS ONLY
# =========================================================
def admin_auth_bg():

    st.markdown("""
    <style>

    [data-testid="stAppViewContainer"]{
        background-image:
        linear-gradient(rgba(0,0,0,0.45),rgba(0,0,0,0.45)),
        url("https://images.unsplash.com/photo-1516321318423-f06f85e504b3");

        background-size:cover;
        background-position:center;
        background-attachment:fixed;
    }

    .glass-auth{
        background: rgba(255,255,255,0.12);
        padding:40px;
        border-radius:25px;
        backdrop-filter: blur(14px);
        box-shadow:0 8px 32px rgba(0,0,0,0.35);
    }

    .auth-title-3d{
        margin: 0 auto 24px;
        padding: 18px 26px;
        display: inline-block;
        color: #ffffff;
        font-size: 30px;
        font-weight: 900;
        text-align: center;
        letter-spacing: 1.2px;
        background: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.25);
        border-radius: 22px;
        box-shadow: 0 18px 45px rgba(0,0,0,0.24),
                    inset 0 1px 0 rgba(255,255,255,0.14);
        position: relative;
        overflow: hidden;
    }

    .auth-title-3d:before{
        content: '';
        position: absolute;
        inset: 0;
        background: linear-gradient(135deg, rgba(56,189,248,0.25), rgba(14,165,233,0.08));
        transform: skewY(-8deg) scale(1.2);
        opacity: 0.55;
        pointer-events: none;
    }

    .auth-header{
        color: white !important;
        font-size: 32px;
        font-weight: 800;
        text-align: center;
        margin-bottom: 18px;
        letter-spacing: 1px;
    }

    h1,h2,h3,p,label{
        color:white !important;
    }

    </style>
    """, unsafe_allow_html=True)


def user_auth_bg():

    st.markdown("""
    <style>

    [data-testid="stAppViewContainer"]{
        background-image:
        linear-gradient(rgba(0,0,0,0.35),rgba(0,0,0,0.35)),
        url("https://images.unsplash.com/photo-1520607162513-77705c0f0d4a");

        background-size:cover;
        background-position:center;
        background-attachment:fixed;
    }

    .glass-auth{
        background: rgba(255,255,255,0.18);
        padding:40px;
        border-radius:25px;
        backdrop-filter: blur(14px);
        box-shadow:0 8px 32px rgba(0,0,0,0.35);
    }

    .auth-title-3d{
        margin: 0 auto 24px;
        padding: 18px 26px;
        display: inline-block;
        color: #ffffff;
        font-size: 30px;
        font-weight: 900;
        text-align: center;
        letter-spacing: 1.2px;
        background: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.25);
        border-radius: 22px;
        box-shadow: 0 18px 45px rgba(0,0,0,0.24),
                    inset 0 1px 0 rgba(255,255,255,0.14);
        position: relative;
        overflow: hidden;
    }

    .auth-title-3d:before{
        content: '';
        position: absolute;
        inset: 0;
        background: linear-gradient(135deg, rgba(56,189,248,0.25), rgba(14,165,233,0.08));
        transform: skewY(-8deg) scale(1.2);
        opacity: 0.55;
        pointer-events: none;
    }

    .auth-header{
        color: white !important;
        font-size: 32px;
        font-weight: 800;
        text-align: center;
        margin-bottom: 18px;
        letter-spacing: 1px;
    }

    h1,h2,h3,p,label{
        color:white !important;
    }

    </style>
    """, unsafe_allow_html=True)
# =========================================================
# DATABASE
# =========================================================
def create_user_table():

    conn = sqlite3.connect("users.db")
    c = conn.cursor()

    c.execute("""
    CREATE TABLE IF NOT EXISTS users(
        username TEXT,
        password TEXT,
        role TEXT
    )
    """)

    conn.commit()
    conn.close()


def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()


def validate_username(username):
    """Allow only alphabetic characters (A-Z, a-z)."""
    if not username:
        return False
    return bool(re.match(r'^[A-Za-z]+$', username))


def validate_password(password):
    """Password rules: min 8 chars, at least 1 uppercase, at least 1 special char."""
    if not password or len(password) < 8:
        return False
    if not re.search(r'[A-Z]', password):
        return False
    if not re.search(r'[^A-Za-z0-9]', password):
        return False
    return True


def register(username,password,role):

    conn = sqlite3.connect("users.db")
    c = conn.cursor()

    c.execute(
        "INSERT INTO users VALUES (?,?,?)",
        (username,hash_password(password),role)
    )

    conn.commit()
    conn.close()


def login(username,password,role):

    conn = sqlite3.connect("users.db")
    c = conn.cursor()

    c.execute(
        "SELECT * FROM users WHERE username=? AND password=? AND role=?",
        (username,hash_password(password),role)
    )

    data = c.fetchone()

    conn.close()

    return data


create_user_table()

# =========================================================
# KARNATAKA DISTRICTS
# =========================================================
districts = {
    "Bangalore": (12.97,77.59),
    "Mysore": (12.29,76.63),
    "Mangalore": (12.91,74.85),
    "Hubli": (15.45,75.00),
    "Belgaum": (15.85,74.50),
    "Davangere": (14.46,75.92),
    "Shimoga": (13.93,75.57),
    "Tumkur": (13.34,77.10),
    "Udupi": (13.34,74.74),
    "Bijapur": (16.83,75.71),
    "Raichur": (16.20,77.35),
    "Gulbarga": (17.32,76.83),
    "Chitradurga": (14.23,76.40),
    "Hassan": (13.00,76.10)
}

# =========================================================
# TRANSACTION GENERATOR
# =========================================================
def generate_tx():

    district = random.choice(list(districts.keys()))

    lat,lon = districts[district]

    amount = random.uniform(50,50000)

    velocity = random.randint(1,10)

    fraud = 1 if (
        amount > 20000 and velocity > 6
    ) or random.random() < 0.15 else 0

    return {
        "time":datetime.now(),
        "amount":float(amount),
        "velocity":int(velocity),
        "district":district,
        "lat":lat,
        "lon":lon,
        "fraud":fraud
    }

# =========================================================
# ML MODELS
# =========================================================
@st.cache_resource
def train_models():

    data=[]

    for _ in range(3000):

        amt=np.random.uniform(50,50000)

        vel=np.random.randint(1,10)

        fraud=1 if amt>20000 and vel>6 else 0

        data.append([amt,vel,fraud])

    df=pd.DataFrame(
        data,
        columns=["amount","velocity","fraud"]
    )

    X=df[['amount','velocity']]

    y=df['fraud']

    models={
        "Logistic":LogisticRegression(),
        "RandomForest":RandomForestClassifier(),
        "GradientBoost":GradientBoostingClassifier(),
        "MLP":MLPClassifier(max_iter=300)
    }

    for m in models.values():
        m.fit(X,y)

    return models


models=train_models()

# =========================================================
# LSTM
# =========================================================
@st.cache_resource
def train_lstm():

    X=np.random.rand(200,5,2)

    y=np.random.randint(0,2,200)

    model=Sequential([
        LSTM(32,input_shape=(5,2)),
        Dense(1,activation='sigmoid')
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy'
    )

    model.fit(X,y,epochs=2,verbose=0)

    return model


lstm_model=train_lstm()

# =========================================================
# SESSION
# =========================================================
if "logged_in" not in st.session_state:
    st.session_state.logged_in=False

if "role" not in st.session_state:
    st.session_state.role=""

if "data" not in st.session_state:
    st.session_state.data=[]

if "stream" not in st.session_state:
    st.session_state.stream=False

# =========================================================
# AUTHENTICATION
# =========================================================
if not st.session_state.logged_in:

    portal = st.sidebar.selectbox(
        "Select Portal",
        ["User Portal","Admin Portal"]
    )

    # =====================================================
    # ADMIN PORTAL
    # =====================================================
    if portal=="Admin Portal":

        admin_auth_bg()

        menu = st.sidebar.selectbox(
            "Admin Menu",
            ["Admin Login","Admin Register"]
        )

        st.markdown('<div class="glass-auth">',unsafe_allow_html=True)
        st.markdown('<div class="auth-title-3d">Credit Card Fraud Detection</div>', unsafe_allow_html=True)

        if menu=="Admin Register":

            st.title("🛡️ Admin Registration")

            u=st.text_input("Admin Username", key="admin_reg_username")

            p=st.text_input(
                "Password",
                type="password",
                key="admin_reg_password"
            )

            if st.button("Create Admin Account", key="admin_register_button"):

                uname = u.strip()
                pwd = p

                if not validate_username(uname):
                    st.error("Admin username must contain letters only (A-Z). No numbers or special characters.")
                elif not validate_password(pwd):
                    st.error("Password must be at least 8 characters and include 1 uppercase letter and 1 special character.")
                else:
                    register(uname, pwd, "admin")
                    st.success("Admin Account Created Successfully")

        else:

            st.title("🛡️ Admin Login")

            u=st.text_input("Admin Username", key="admin_login_username")

            p=st.text_input(
                "Password",
                type="password",
                key="admin_login_password"
            )

            if st.button("Admin Login", key="admin_login_button"):

                if login(u,p,"admin"):

                    st.session_state.logged_in=True
                    st.session_state.role="admin"

                    st.success("Admin Login Successful")

                    st.rerun()

                else:
                    st.error("Invalid Admin Credentials")

        st.markdown('</div>',unsafe_allow_html=True)

    # =====================================================
    # USER PORTAL
    # =====================================================
    else:

        user_auth_bg()

        menu = st.sidebar.selectbox(
            "User Menu",
            ["User Login","User Register"]
        )

        st.markdown('<div class="glass-auth">',unsafe_allow_html=True)
        st.markdown('<div class="auth-title-3d">Credit Card Fraud Detection</div>', unsafe_allow_html=True)

        if menu=="User Register":

            st.title("👤 User Registration")

            u=st.text_input("Username", key="user_reg_username")

            p=st.text_input(
                "Password",
                type="password",
                key="user_reg_password"
            )

            if st.button("Create User Account", key="user_register_button"):

                uname = u.strip()
                pwd = p

                if not validate_username(uname):
                    st.error("Username must contain letters only (A-Z). No numbers or special characters.")
                elif not validate_password(pwd):
                    st.error("Password must be at least 8 characters and include 1 uppercase letter and 1 special character.")
                else:
                    register(uname, pwd, "user")
                    st.success("User Account Created Successfully")

        else:

            st.title("👤 User Login")

            u=st.text_input("Username", key="user_login_username")

            p=st.text_input(
                "Password",
                type="password",
                key="user_login_password"
            )

            if st.button("User Login", key="user_login_button"):

                if login(u,p,"user"):

                    st.session_state.logged_in=True
                    st.session_state.role="user"

                    st.success("User Login Successful")

                    st.rerun()

                else:
                    st.error("Invalid User Credentials")

        st.markdown('</div>',unsafe_allow_html=True)

# =========================================================
# MAIN APP
# =========================================================
else:
    # =====================================================
    # GENERATE DEFAULT DATA
    # =====================================================
    if len(st.session_state.data)==0:

        data=[]

        for _ in range(400):

            tx=generate_tx()

            preds={
                name:model.predict(
                    [[tx["amount"],tx["velocity"]]]
                )[0]
                for name,model in models.items()
            }

            tx["prediction"]=int(max(preds.values()))

            data.append(tx)

        st.session_state.data=data

    df=pd.DataFrame(st.session_state.data)

    # =====================================================
    # ADMIN PANEL
    # =====================================================
    if st.session_state.role=="admin":

        page = st.sidebar.radio(
            "🏠 Admin Navigation",
            [
                "Admin Home",
                "Live Dashboard",
                "EDA",
                "Model Lab",
                "Fraud Maps",
                "Download Reports",
                "User Monitoring",
                "Logout"
            ]
        )

        # =================================================
        # ADMIN HOME
        # =================================================
        if page=="Admin Home":

            st.markdown("""
<div class="cyber-logo">
    <img src="https://cdn-icons-png.flaticon.com/512/3064/3064197.png">
</div>

<div class="main-title">
    💳 AI Fraud Detection Admin Center
</div>
""", unsafe_allow_html=True)

            c1,c2,c3,c4=st.columns(4)

            c1.metric(
                "Transactions",
                len(df)
            )

            c2.metric(
                "Frauds",
                int(df["prediction"].sum())
            )

            c3.metric(
                "Fraud %",
                f"{round(df['prediction'].mean()*100,2)}%"
            )

            c4.metric(
                "Districts",
                len(df["district"].unique())
            )

            st.plotly_chart(
                px.area(
                    df,
                    x="time",
                    y="amount",
                    title="Live Transaction Flow"
                ),
                use_container_width=True
            )

            with st.expander("About this Project & Admin Notes", expanded=False):
                                st.markdown("""
- **Purpose & Data**: This app is a demonstration of transaction-level fraud detection using synthetic data. Each record contains `time`, `amount`, `velocity`, `district`, `lat`, `lon` and a demo `fraud` label. The generator is for experimentation only — replace with real, labeled transactions before any production use.

- **Recommended Features (engineer these from raw data)**:
    - Transaction-level: `amount`, merchant category, channel (online/pos), currency.
    - Behavioral: rolling averages, transaction counts, inter-transaction time, velocity features (transactions per window), amount ratios to historical average.
    - Device & Network: IP, device ID, geolocation distance from home, new device indicator.
    - Identity: customer tenure, credit score buckets, prior fraud flags.

- **Modeling Guidance**:
    - Start with interpretable models (`LogisticRegression`, tree-based) and validate with cross-validation or time-based splits.
    - Handle class imbalance with class weights, resampling (SMOTE) or focal loss for neural nets.
    - Tune decision thresholds by business metrics (precision @ acceptable recall or vice versa) rather than default 0.5.

- **Evaluation Metrics**:
    - Track Precision, Recall, F1, AUC-ROC and Precision-Recall AUC. For rare-fraud problems, PR AUC and Recall at a fixed Precision are often more actionable.
    - Monitor confusion matrix and cost-sensitive metrics (cost of false positives vs false negatives).

- **Operational Considerations**:
    - Use incremental/periodic retraining and monitor data drift (feature distributions, volume changes).
    - Log inputs, model scores, and decisions for audit and post-event analysis.
    - Add explainability (SHAP/LIME) for high-risk alerts to support investigator triage.
    - Secure credentials: do not store plaintext passwords; move to a secure secrets store for production.

- **Deployment Notes**:
    - For real-time scoring, serve the model via a low-latency API and batch offline scoring for enrichment.
    - Implement alert throttling and human-in-the-loop review to reduce operational burden.

- **Next Steps for Production**:
    1. Replace synthetic data with labeled historical transactions and preserve privacy/anonymization.
    2. Build robust features (customer history + device/network signals).
    3. Evaluate models under production-like conditions and define SLAs for precision/recall.
    4. Add monitoring, alerting, and a secure CI/CD pipeline for model updates.

This summary is meant to guide next steps when turning this demo into a production-capable fraud detection system.
""", unsafe_allow_html=True)

        # =================================================
        # LIVE DASHBOARD
        # =================================================
        if page == "Live Dashboard":
            st.title("📊 Real-Time Fraud Monitoring")

            if st.button("🔄 Reset Data"):
                st.session_state.data=[]

            st.session_state.stream = st.checkbox(
                "▶ Auto Stream",
                value=st.session_state.stream,
                key="auto_stream"
            )

            if st.session_state.stream:

                new_data=[]

                for _ in range(20):

                    tx=generate_tx()

                    preds={
                        name:model.predict(
                            [[tx["amount"],tx["velocity"]]]
                        )[0]
                        for name,model in models.items()
                    }

                    tx["prediction"]=int(max(preds.values()))

                    new_data.append(tx)

                st.session_state.data.extend(new_data)

                time.sleep(1)

                st.rerun()

            df=pd.DataFrame(st.session_state.data)

            def highlight(r):

                if int(r["prediction"])==1:
                    return ['background-color:red;color:white']*len(r)

                return ['']*len(r)

            st.dataframe(
                df.tail(20).style.apply(highlight,axis=1),
                use_container_width=True
            )

            st.plotly_chart(
                px.line(
                    df,
                    x="time",
                    y="amount",
                    title="Transaction Trend"
                ),
                use_container_width=True
            )

            st.plotly_chart(
                px.scatter(
                    df,
                    x="velocity",
                    y="amount",
                    color="prediction",
                    title="Fraud Pattern Detection"
                ),
                use_container_width=True
            )

            if not df.empty and int(df.iloc[-1]["prediction"])==1:

                st.markdown(
                    '<div class="blink">🚨 FRAUD ALERT DETECTED 🚨</div>',
                    unsafe_allow_html=True
                )

        # =================================================
        # EDA
        # =================================================
        elif page=="EDA":

            st.title("📈 Exploratory Data Analysis")

            st.plotly_chart(
                px.histogram(
                    df,
                    x="amount",
                    title="Amount Distribution"
                ),
                use_container_width=True
            )

            st.plotly_chart(
                px.scatter(
                    df,
                    x="velocity",
                    y="amount",
                    color="prediction",
                    title="Fraud Analysis"
                ),
                use_container_width=True
            )

            region=df.groupby("district")["prediction"].sum().reset_index()

            st.plotly_chart(
                px.bar(
                    region,
                    x="district",
                    y="prediction",
                    color="prediction",
                    title="District Fraud Cases"
                ),
                use_container_width=True
            )

        # =================================================
        # MODEL LAB
        # =================================================
        elif page=="Model Lab":

            st.title("🧠 AI Model Comparison")

            X=df[['amount','velocity']]

            y=df['fraud']

            results=[]

            for name,m in models.items():

                p=m.predict(X)

                results.append({
                    "Model":name,
                    "Accuracy":accuracy_score(y,p),
                    "Precision":precision_score(y,p),
                    "Recall":recall_score(y,p),
                    "F1":f1_score(y,p)
                })

            res=pd.DataFrame(results)

            st.dataframe(
                res,
                use_container_width=True
            )

            st.plotly_chart(
                px.bar(
                    res,
                    x="Model",
                    y="F1",
                    color="F1",
                    title="Model Performance"
                ),
                use_container_width=True
            )

            st.subheader("🧠 LSTM Fraud Prediction")

            seq=np.random.rand(1,5,2)

            pred=lstm_model.predict(seq)[0][0]

            st.metric(
                "Fraud Probability",
                round(float(pred),3)
            )

        # =================================================
        # MAPS
        # =================================================
        elif page=="Fraud Maps":

            st.title("🗺️ Karnataka Fraud Heatmaps")

            st.plotly_chart(
                px.scatter_mapbox(
                    df,
                    lat="lat",
                    lon="lon",
                    color="prediction",
                    size="amount",
                    zoom=5,
                    mapbox_style="open-street-map"
                ),
                use_container_width=True
            )

            st.plotly_chart(
                px.density_mapbox(
                    df,
                    lat="lat",
                    lon="lon",
                    z="prediction",
                    radius=25,
                    center=dict(lat=15,lon=76),
                    zoom=5,
                    mapbox_style="open-street-map"
                ),
                use_container_width=True
            )

        # =================================================
        # DOWNLOAD
        # =================================================
        elif page=="Download Reports":

            st.title("⬇️ Download Reports")

            # 3D Styled Buttons
            st.markdown("""
            <style>
            div.stDownloadButton > button:first-child {
                background: linear-gradient(145deg, #4CAF50, #2E7D32);
                color: white;
                border: none;
                padding: 12px 25px;
                font-size: 16px;
                font-weight: bold;
                border-radius: 12px;
                box-shadow: 0 6px #1B5E20;
                transition: all 0.2s ease-in-out;
            }

            div.stDownloadButton > button:first-child:hover {
                background: linear-gradient(145deg, #66BB6A, #388E3C);
                transform: translateY(-2px);
                box-shadow: 0 8px #1B5E20;
            }

            div.stDownloadButton > button:first-child:active {
                transform: translateY(4px);
                box-shadow: 0 2px #1B5E20;
            }
            </style>
            """, unsafe_allow_html=True)

            fraud=df[df["prediction"]==1]

            st.download_button(
                "Download All Transactions",
                df.to_csv(index=False),
                "all_transactions.csv"
            )

            st.download_button(
                "Download Fraud Transactions",
                fraud.to_csv(index=False),
                "fraud_transactions.csv"
            )

        # =================================================
        # USER MONITORING
        # =================================================
        elif page=="User Monitoring":

            st.title("👥 User Fraud Monitoring")

            city=df.groupby("district").agg({
                "prediction":"sum",
                "amount":"mean"
            }).reset_index()

            city.columns=[
                "District",
                "Fraud Cases",
                "Average Amount"
            ]

            st.dataframe(
                city,
                use_container_width=True
            )

            st.plotly_chart(
                px.bar(
                    city,
                    x="District",
                    y="Fraud Cases",
                    color="Fraud Cases",
                    title="District Wise Fraud Cases"
                ),
                use_container_width=True
            )

        # =================================================
        # LOGOUT
        # =================================================
        elif page=="Logout":

            st.session_state.logged_in=False
            st.session_state.role=""
            st.session_state.data=[]

            st.rerun()

    # =====================================================
    # USER PANEL
    # =====================================================
    else:

        page = st.sidebar.radio(
            "👤 User Navigation",
            [
                "User Home",
                "City Fraud Monitor",
                "Risk Analysis",
                "Safe Banking Guide",
                "Logout"
            ]
        )

        # =================================================
        # USER HOME
        # =================================================
        if page=="User Home":

            st.title("👤 Fraud Awareness Dashboard")

            c1,c2,c3=st.columns(3)

            c1.metric(
                "Transactions",
                len(df)
            )

            c2.metric(
                "Fraud Cases",
                int(df["prediction"].sum())
            )

            c3.metric(
                "Risk %",
                f"{round(df['prediction'].mean()*100,2)}%"
            )

            st.plotly_chart(
                px.line(
                    df,
                    x="time",
                    y="amount",
                    color="district",
                    title="City Wise Transaction Monitoring"
                ),
                use_container_width=True
            )

        # =================================================
        # CITY FRAUD MONITOR
        # =================================================
        elif page=="City Fraud Monitor":

            st.title("🌍 Karnataka City Fraud Monitoring")

            city=df.groupby("district").agg({
                "prediction":"sum",
                "amount":"mean"
            }).reset_index()

            city.columns=[
                "City",
                "Fraud Cases",
                "Average Amount"
            ]

            st.dataframe(
                city,
                use_container_width=True
            )

            st.plotly_chart(
                px.bar(
                    city,
                    x="City",
                    y="Fraud Cases",
                    color="Fraud Cases",
                    title="City Wise Fraud Cases"
                ),
                use_container_width=True
            )

            st.plotly_chart(
                px.pie(
                    city,
                    names="City",
                    values="Fraud Cases",
                    title="Fraud Distribution"
                ),
                use_container_width=True
            )

        # =================================================
        # RISK ANALYSIS
        # =================================================
        elif page=="Risk Analysis":

            st.title("⚠️ Fraud Risk Analysis")

            high=df[df["amount"]>20000]

            st.subheader("🚨 High Risk Transactions")

            st.dataframe(
                high.tail(20),
                use_container_width=True
            )

            st.plotly_chart(
                px.scatter(
                    df,
                    x="velocity",
                    y="amount",
                    color="prediction",
                    size="amount",
                    hover_data=["district"],
                    title="Fraud Risk Pattern"
                ),
                use_container_width=True
            )

            st.plotly_chart(
                px.box(
                    df,
                    y="amount",
                    color="prediction",
                    title="Fraud Outlier Analysis"
                ),
                use_container_width=True
            )

            risk_city=df.groupby(
                "district"
            )["prediction"].sum().reset_index()

            st.plotly_chart(
                px.bar(
                    risk_city,
                    x="district",
                    y="prediction",
                    color="prediction",
                    title="High Risk Districts"
                ),
                use_container_width=True
            )

        # =================================================
        # SAFE BANKING
        # =================================================
        elif page=="Safe Banking Guide":

            st.title("🏦 Safe Banking & Fraud Prevention")

            st.success("""
            🔐 Never share OTP or PIN

            🔐 Avoid suspicious transaction links

            🔐 Enable SMS banking alerts

            🔐 Use secure banking applications

            🔐 Monitor bank activity regularly

            🔐 Report fraud immediately
                       
            🔐 Contact Your Bank To know your transaction details
            """)

            st.markdown("""
            <div style="background-color: #f0f8ff; padding: 15px; border-radius: 8px; margin-top: 20px;">
                <h3>⚠️ Report Fraud</h3>
                <p>In case of any fraud, contact the cyber cell immediately:</p>
                <a href="https://cybercrime.gov.in/" target="_blank" style="display: inline-block; background-color: #dc3545; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px; font-weight: bold; margin-top: 10px;">
                    📞 Contact National Cyber Crime Portal
                </a>
                <p style="margin-top: 15px; font-size: 14px;">
                    <strong>Emergency Number:</strong> 1930 (Toll-free)<br>
                    <strong>Website:</strong> <a href="https://cybercrime.gov.in/" target="_blank" style="color: #0066cc;">https://cybercrime.gov.in/</a>
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.plotly_chart(
                px.histogram(
                    df,
                    x="amount",
                    title="Transaction Awareness"
                ),
                use_container_width=True
            )

        # =================================================
        # LOGOUT
        # =================================================
        elif page=="Logout":

            st.session_state.logged_in=False
            st.session_state.role=""
            st.session_state.data=[]

            st.rerun()