
import streamlit as st
import requests

st.set_page_config(
    page_title="Instamart Customer Intelligence",
    page_icon="🛒",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000/predict"

st.title("🛒 Instamart Customer Lapse Prediction")
st.caption(
    "Interactive demonstration powered by the existing Part B "
    "Random Forest pipeline."
)

st.info(
    "Enter customer information below. The dashboard sends the "
    "details to the FastAPI prediction service."
)

with st.form("customer_form"):
    left, right = st.columns(2)

    with left:
        frequency = st.number_input(
            "Purchase Frequency", min_value=1, value=5, step=1
        )
        monetary = st.number_input(
            "Total Spending (₹)", min_value=0.0, value=2000.0
        )
        avg_disc_pct = st.number_input(
            "Average Discount (%)", min_value=0.0, value=10.0
        )
        avg_delivery = st.number_input(
            "Average Delivery Time (minutes)",
            min_value=0.0, value=30.0
        )
        recency = st.number_input(
            "Recency (days)", min_value=0, value=15, step=1
        )
        cancellation_rate = st.number_input(
            "Cancellation Rate (0–1)",
            min_value=0.0, max_value=1.0, value=0.0
        )

    with right:
        favourite_category = st.selectbox(
            "Favourite Category",
            ["Dairy", "Grocery", "Electronics", "Snacks", "Personal Care"]
        )
        city = st.selectbox(
            "City",
            ["Delhi", "Mumbai", "Bangalore", "Chennai", "Hyderabad", "Pune"]
        )
        age = st.number_input("Age", min_value=1, value=25, step=1)
        gender = st.selectbox("Gender", ["female", "male"])
        tenure_days = st.number_input(
            "Customer Tenure (days)", min_value=0, value=180, step=1
        )

    submitted = st.form_submit_button(
        "Predict Customer Lapse",
        use_container_width=True
    )

if submitted:
    customer_data = {
        "frequency": int(frequency),
        "monetary": float(monetary),
        "avg_disc_pct": float(avg_disc_pct),
        "avg_delivery": float(avg_delivery),
        "recency": int(recency),
        "cancellation_rate": float(cancellation_rate),
        "favourite_category": favourite_category,
        "city": city,
        "age": int(age),
        "gender": gender,
        "tenure_days": int(tenure_days)
    }

    try:
        with st.spinner("Requesting prediction from the API..."):
            response = requests.post(
                API_URL, json=customer_data, timeout=30
            )

        if response.status_code == 200:
            result = response.json()
            probability = float(result["lapse_probability"])

            st.subheader("Prediction Result")
            st.metric("Customer Status", result["prediction_label"])
            st.metric("Lapse Probability", f"{probability:.2%}")
            st.progress(max(0.0, min(1.0, probability)))

            if result["prediction"] == 1:
                st.warning(
                    "The model predicts that this customer is likely to lapse."
                )
            else:
                st.success(
                    "The model predicts that this customer is not lapsed."
                )

            st.caption(
                "This is a model prediction, not a confirmed customer outcome."
            )
        else:
            st.error(f"API returned HTTP {response.status_code}.")
            st.json(response.json())

    except requests.exceptions.RequestException as error:
        st.error(f"Could not connect to the FastAPI service: {error}")
