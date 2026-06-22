import streamlit as st

def apply_industrial_theme():
    st.markdown("""
    <style>

    :root {
        --primary: #ff7b00;
        --secondary: #ffaa33;
        --background: #0f1117;
        --card: #1b1f2a;
        --border: #2c3444;
        --text: #ffffff;
        --muted: #9ca3af;
        --success: #16a34a;
        --warning: #f59e0b;
        --danger: #dc2626;
    }

    .stApp {
        background-color: var(--background);
    }

    section[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid var(--border);
    }

    section[data-testid="stSidebar"] * {
        color: white !important;
    }

    h1 {
        color: white !important;
        font-weight: 800 !important;
        letter-spacing: -1px;
    }

    h2,h3,h4 {
        color: white !important;
    }

    .stMetric {
        background: var(--card);
        padding: 18px;
        border-radius: 14px;
        border: 1px solid var(--border);
    }

    div[data-testid="metric-container"] {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 15px;
    }

    div[data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid var(--border);
    }

    .stButton > button {
        background: linear-gradient(
            135deg,
            #ff7b00,
            #ff9900
        );

        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 700;
        padding: 0.6rem 1.2rem;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
    }

    .stAlert {
        border-radius: 12px;
    }

    .block-container {
        padding-top: 2rem;
        max-width: 95%;
    }

    footer {
        visibility: hidden;
    }

    #MainMenu {
        visibility: hidden;
    }

    </style>
    """, unsafe_allow_html=True)