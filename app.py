import streamlit as st
import pandas as pd
import numpy as np
import sqlite3, hashlib, random, time
from datetime import datetime
import plotly.express as px

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Fraud Detection System", layout="wide")

# ---------------- STYLE ----------------
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg,#eef2f3,#dfe9f3);
}
.blink {
    animation: blink 1s infinite;
    color:red;
    font-size:22px;
    font-weight:bold;
}
@keyframes blink {50% {opacity:0;}}
</style>
""", unsafe_allow_html=True)

# ---------------- DATABASE ----------------
def create_user_table():
    conn=sqlite3.connect("users.db")
    c=conn.cursor()
    c.execute("CREATE TABLE IF NOT EXISTS users(username TEXT,password TEXT)")
    conn.commit(); conn.close()

def hash_password(p): return hashlib.sha256(p.encode()).hexdigest()

def register(u,p):
    conn=sqlite3.connect("users.db")
    c=conn.cursor()
    c.execute("INSERT INTO users VALUES (?,?)",(u,hash_password(p)))
    conn.commit(); conn.close()

def login(u,p):
    conn=sqlite3.connect("users.db")
    c=conn.cursor()
    c.execute("SELECT * FROM users WHERE username=? AND password=?",(u,hash_password(p)))
    data=c.fetchone(); conn.close()
    return data

create_user_table()

# ---------------- KARNATAKA ----------------
districts = {
    "Bangalore": (12.97,77.59),"Mysore": (12.29,76.63),
    "Mangalore": (12.91,74.85),"Hubli": (15.45,75.00),
    "Belgaum": (15.85,74.50),"Davangere": (14.46,75.92),
    "Shimoga": (13.93,75.57),"Tumkur": (13.34,77.10),
    "Udupi": (13.34,74.74),"Bijapur": (16.83,75.71),
    "Raichur": (16.20,77.35),"Gulbarga": (17.32,76.83),
    "Chitradurga": (14.23,76.40),"Hassan": (13.00,76.10)
}

def generate_tx():
    d=random.choice(list(districts.keys()))
    lat,lon=districts[d]
    amount=random.uniform(50,50000)
    velocity=random.randint(1,10)

    # ✅ FIX: ensure fraud appears
    fraud = 1 if (amount>20000 and velocity>6) or random.random()<0.15 else 0

    return {"time":datetime.now(),"amount":float(amount),"velocity":int(velocity),
            "district":d,"lat":lat,"lon":lon,"fraud":fraud}

# ---------------- ML MODELS ----------------
@st.cache_resource
def train_models():
    data=[]
    for _ in range(3000):
        amt=np.random.uniform(50,50000)
        vel=np.random.randint(1,10)
        fraud=1 if amt>20000 and vel>6 else 0
        data.append([amt,vel,fraud])

    df=pd.DataFrame(data,columns=["amount","velocity","fraud"])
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

# ---------------- LSTM ----------------
@st.cache_resource
def train_lstm():
    X=np.random.rand(200,5,2)
    y=np.random.randint(0,2,200)

    model=Sequential([
        LSTM(32,input_shape=(5,2)),
        Dense(1,activation='sigmoid')
    ])
    model.compile(optimizer='adam',loss='binary_crossentropy')
    model.fit(X,y,epochs=2,verbose=0)

    return model

lstm_model=train_lstm()

# ---------------- SESSION ----------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in=False
if "data" not in st.session_state:
    st.session_state.data=[]
if "stream" not in st.session_state:
    st.session_state.stream=False

# ---------------- AUTH ----------------
if not st.session_state.logged_in:

    menu=st.sidebar.selectbox("Menu",["Login","Register"])

    if menu=="Register":
        st.title("Register")
        u=st.text_input("Username")
        p=st.text_input("Password",type="password")
        if st.button("Create"):
            register(u,p)
            st.success("Account created")

    else:
        st.title("Login")
        u=st.text_input("Username")
        p=st.text_input("Password",type="password")
        if st.button("Login"):
            if login(u,p):
                st.session_state.logged_in=True
                st.rerun()
            else:
                st.error("Invalid credentials")

# ---------------- MAIN ----------------
else:

    page=st.sidebar.radio("Navigation",
        ["Home","Dashboard","EDA","Model Lab","Map","Download","Logout"])

    # HOME
    if page=="Home":
        st.title("💳 Karnataka Fraud Detection System")

        df=pd.DataFrame(st.session_state.data)

        if not df.empty:
            df=df.dropna()

        c1,c2,c3=st.columns(3)
        c1.metric("Transactions",len(df))
        c2.metric("Frauds",int(df["prediction"].sum()) if not df.empty else 0)
        c3.metric("Fraud %",f"{round(df['prediction'].mean()*100,2) if not df.empty else 0}%")

        if not df.empty:
            st.plotly_chart(px.area(df,x="time",y="amount",title="Transaction Flow"))

    # DASHBOARD
    elif page=="Dashboard":

        st.title("📊 Live Monitoring")

        if st.button("🔄 Reset Data"):
            st.session_state.data=[]

        st.session_state.stream=st.toggle("▶ Auto Stream",value=st.session_state.stream)

        if st.session_state.stream:

            new_data=[]
            for _ in range(20):
                tx=generate_tx()

                preds={name:model.predict([[tx["amount"],tx["velocity"]]])[0]
                       for name,model in models.items()}

                tx["prediction"]=int(max(preds.values()))

                tx={
                    "time":tx["time"],
                    "amount":float(tx["amount"]),
                    "velocity":int(tx["velocity"]),
                    "district":tx["district"],
                    "lat":float(tx["lat"]),
                    "lon":float(tx["lon"]),
                    "fraud":int(tx["fraud"]),
                    "prediction":int(tx["prediction"])
                }

                new_data.append(tx)

            st.session_state.data.extend(new_data)

            time.sleep(1)
            st.rerun()

        df=pd.DataFrame(st.session_state.data)

        # ✅ FIX: strong clean
        if not df.empty:
            df=df.dropna(subset=["time","amount","velocity","district","lat","lon","fraud","prediction"])
            df=df.reset_index(drop=True)

        if not df.empty:

            # ✅ FIX: highlight working
            def highlight(r):
                if int(r.get("prediction",0))==1:
                    return ['background-color:red;color:white']*len(r)
                return ['']*len(r)

            st.dataframe(df.tail(20).style.apply(highlight,axis=1))

            st.plotly_chart(px.line(df,x="time",y="amount",title="Transaction Trend"))
            st.plotly_chart(px.histogram(df,x="amount",title="Amount Distribution"))
            st.plotly_chart(px.scatter(df,x="velocity",y="amount",color="prediction",title="Fraud Pattern"))
            st.plotly_chart(px.box(df,y="amount",title="Outlier Detection"))

            if len(df)>0 and int(df.iloc[-1]["prediction"])==1:
                st.markdown('<div class="blink">🚨 FRAUD ALERT 🚨</div>',unsafe_allow_html=True)

    # EDA
    elif page=="EDA":
        st.title("📊 Exploratory Data Analysis")

        if len(st.session_state.data)>0:
            df=pd.DataFrame(st.session_state.data)
        else:
            df=pd.DataFrame([generate_tx() for _ in range(500)])

        df=df.dropna()

        st.plotly_chart(px.histogram(df,x="amount"))
        st.plotly_chart(px.scatter(df,x="velocity",y="amount",color="fraud"))
        st.plotly_chart(px.box(df,y="amount"))

        region=df.groupby("district")["fraud"].sum().reset_index()
        st.plotly_chart(px.bar(region,x="district",y="fraud"))

    # MODEL LAB
    elif page=="Model Lab":
        st.title("🧠 Model Comparison")

        df=pd.DataFrame([generate_tx() for _ in range(500)])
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
        st.dataframe(res)

        st.plotly_chart(px.bar(res,x="Model",y="F1"))

        st.subheader("🧠 LSTM Prediction")
        seq=np.random.rand(1,5,2)
        pred=lstm_model.predict(seq)[0][0]
        st.metric("Fraud Probability",round(float(pred),3))

    # MAP
    elif page=="Map":
        st.title("🗺️ Karnataka Fraud Maps")

        df=pd.DataFrame(st.session_state.data)

        if not df.empty:
            df=df.dropna()

            region=st.selectbox("Select Region",["All"]+list(df["district"].unique()))
            if region!="All":
                df=df[df["district"]==region]

              # ✅ ADD THIS TITLE
            st.subheader("📍 Transaction Map (Color = Fraud, Size = Amount)")

            st.plotly_chart(px.scatter_mapbox(
                df,lat="lat",lon="lon",color="prediction",
                size="amount",zoom=6,mapbox_style="open-street-map"
            ))

             # ✅ ADD THIS TITLE
            st.subheader("🔥 Fraud Density Heatmap (High Fraud Areas)")

            st.plotly_chart(px.density_mapbox(
                df,lat="lat",lon="lon",z="prediction",
                radius=25,center=dict(lat=15,lon=76),
                zoom=6,mapbox_style="open-street-map"
            ))

        

    # DOWNLOAD
    elif page=="Download":
        df=pd.DataFrame(st.session_state.data)

        if not df.empty:
            fraud=df[df["prediction"]==1]
            st.download_button("Download All",df.to_csv(index=False),"all.csv")
            st.download_button("Download Fraud",fraud.to_csv(index=False),"fraud.csv")

    # LOGOUT
    elif page=="Logout":
        st.session_state.logged_in=False
        st.session_state.data=[]
        st.rerun()