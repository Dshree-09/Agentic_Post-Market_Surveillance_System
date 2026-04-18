import streamlit as st
import requests
import json
import pandas as pd
import time
from datetime import datetime

# API Configuration
API_URL = "http://backend:8000"

st.set_page_config(
    page_title="Agentic PMS Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Glassmorphism and animations
st.markdown("""
<style>
/* Base Theme overrides */
.stApp {
    background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
    color: #ffffff;
}

/* Glassmorphism Containers */
.glass-container {
    background: rgba(255, 255, 255, 0.05);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border-radius: 15px;
    border: 1px solid rgba(255, 255, 255, 0.1);
    padding: 20px;
    margin-bottom: 20px;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}

.glass-container:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.4);
}

/* Typography styles */
h1, h2, h3 {
    font-family: 'Inter', sans-serif;
    color: #e0e6ed;
    font-weight: 600;
}

/* Metric styling */
.metric-box {
    text-align: center;
    padding: 15px;
    border-radius: 10px;
    background: rgba(0, 255, 204, 0.05);
    border: 1px solid rgba(0, 255, 204, 0.2);
}

.metric-value {
    font-size: 2rem;
    font-weight: bold;
    color: #00ffcc;
}

/* Alerts */
.alert-box {
    background: rgba(255, 80, 80, 0.1);
    border-left: 5px solid #ff5050;
    padding: 15px;
    border-radius: 5px;
    margin-bottom: 10px;
}

/* Animation */
@keyframes pulse {
    0% { transform: scale(1); }
    50% { transform: scale(1.05); }
    100% { transform: scale(1); }
}

.pulsing-icon {
    animation: pulse 2s infinite;
    display: inline-block;
    color: #ff5050;
}
</style>
""", unsafe_allow_html=True)

def dashboard():
    st.markdown("<h1>🏥 Agentic Post-Market Surveillance</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #a0aec0;'>Automated Regulatory Compliance via Multi-Agent LangGraph Architecture</p>", unsafe_allow_html=True)
    
    st.sidebar.header("Control Panel")
    device_id = st.sidebar.text_input("Device ID", value="MD-1000")
    days_back = st.sidebar.slider("Analysis Window (Days)", 7, 365, 30)
    
    if st.sidebar.button("🚀 Run Agentic Surveillance", use_container_width=True):
        with st.spinner("Initializing LangGraph Agents..."):
            try:
                # Trigger the API
                response = requests.post(
                    f"{API_URL}/api/surveillance/run",
                    json={"device_id": device_id, "days_back": days_back}
                )
                
                if response.status_code == 200:
                    data = response.json()
                    display_results(data)
                else:
                    st.error(f"Execution Failed: {response.text}")
                    
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to backend API.")
                
            except Exception as e:
                st.error(f"An error occurred: {e}")
    else:
        # Show default dashboard widgets
        st.markdown("""
            <div class='glass-container'>
                <h3>System Status</h3>
                <p>Welcome to the AI-driven Post-Market Surveillance system.</p>
                <p>Enter a Device ID in the sidebar and trigger the surveillance to begin analysis across 4 data streams: Complaints, Field Reports, Manufacturing CSVs, and External APIs.</p>
            </div>
        """, unsafe_allow_html=True)

def display_results(data):
    st.markdown("---")
    st.markdown("## Analysis Results")
    
    # Metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
            <div class='glass-container metric-box'>
                <div>Execution Time</div>
                <div class='metric-value'>{data.get('execution_time_seconds', 0):.2f}s</div>
                <div style='color: #a0aec0; font-size: 0.8rem;'>Traditional: ~10 hours</div>
            </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown(f"""
            <div class='glass-container metric-box'>
                <div>Anomalies Detected</div>
                <div class='metric-value'>{data.get('anomalies_found', 0)}</div>
                <div style='color: #a0aec0; font-size: 0.8rem;'>Statistical significance (p < 0.05)</div>
            </div>
        """, unsafe_allow_html=True)
        
    with col3:
        mdr_color = "#ff5050" if data.get('mdr_required') else "#00ffcc"
        mdr_text = "REQUIRED" if data.get('mdr_required') else "NOT REQUIRED"
        st.markdown(f"""
            <div class='glass-container metric-box'>
                <div>Form 3500A Status</div>
                <div class='metric-value' style='color: {mdr_color};'>{mdr_text}</div>
                <div style='color: #a0aec0; font-size: 0.8rem;'>Automated Generation</div>
            </div>
        """, unsafe_allow_html=True)
        
    # Alerts Section
    st.markdown("### <span class='pulsing-icon'>⚡</span> Critical Alerts", unsafe_allow_html=True)
    alerts = data.get('alerts', [])
    if alerts:
        for alert in alerts:
            st.markdown(f"<div class='alert-box'>🚨 {alert}</div>", unsafe_allow_html=True)
    else:
        st.success("No critical alerts detected in the analyzed time window.")

    # Form 3500A Extraction details (Mock)
    if data.get('mdr_required'):
        st.markdown("---")
        st.markdown("### 📋 Generated FDA Form 3500A (Draft)")
        st.markdown("""
            <div class='glass-container'>
                <p>The system has automatically generated a draft MDR based on LangGraph router logic.</p>
                <p>In a full production environment, this would display the validated MedWatch PDF.</p>
            </div>
        """, unsafe_allow_html=True)
        
if __name__ == "__main__":
    dashboard()
