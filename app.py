
import streamlit as st
import joblib

@st.cache_resource
def load_message_model():
    return joblib.load("message_model.pkl")

message_model = load_message_model()

st.set_page_config(
    page_title="AI Shield",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ AI SHIELD")
st.subheader("Smart Spam & Scam Protection System")

st.write(
    "Your intelligent assistant for detecting "
    "spam messages, suspicious links and risky phone numbers."
)

st.divider()

st.header("Security Dashboard")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Messages Scanned", "0")
col2.metric("Links Scanned", "0")
col3.metric("Calls Checked", "0")
col4.metric("Warnings", "0")

st.divider()

st.header("Manual Scan Centre")

tab1, tab2, tab3 = st.tabs([
    "Message Scanner",
    "Link Scanner",
    "Phone Number Scanner"
])


with tab1:
    st.subheader("Check a Message")

    message = st.text_area(
        "Paste your message here:",
        placeholder="Enter SMS, WhatsApp message or any text..."
    )

    if st.button("Analyze Message"):
        if message.strip():

            prediction = message_model.predict([message])[0]

            probabilities = message_model.predict_proba([message])[0]

            spam_probability = probabilities[1] * 100
            normal_probability = probabilities[0] * 100

            st.write(
                "Spam Probability:",
                round(spam_probability, 2),
                "%"
            )

            st.write(
                "Normal Probability:",
                round(normal_probability, 2),
                "%"
            )

            if prediction == 1:
                st.error("SPAM MESSAGE DETECTED")
            else:
                st.success("LIKELY NORMAL MESSAGE")

        else:
            st.warning("Please enter a message first.")


with tab2:
    st.subheader("Check a Suspicious Link")

    url = st.text_input(
        "Enter URL:",
        placeholder="https://example.com"
    )

    if st.button("Analyze Link"):
        if url.strip():
            st.info("URL received. Link detection model is coming next.")
        else:
            st.warning("Please enter a URL first.")

with tab3:
    st.subheader("Check a Phone Number")

    number = st.text_input(
        "Enter Phone Number:",
        placeholder="+92XXXXXXXXXX"
    )

    if st.button("Analyze Number"):
        if number.strip():
            st.info("Number received. Phone risk analysis is coming next.")
        else:
            st.warning("Please enter a number first.")

st.divider()

st.caption(
    "AI Shield v1.0 | Built with Python and Streamlit"
)

