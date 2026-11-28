
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Online Shopping Purchase Predictor",
    page_icon="🛒",
    layout="wide"
)


# --------------------------------------------------
# 2. FILE PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "JNotebook"
    / "final_online_shoppers_model.pkl"
)

PROFILE_IMAGE = (
    BASE_DIR
    / "assets"
    / "profile.jpg"
)


# --------------------------------------------------
# 3. LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    model_artifact = joblib.load(MODEL_PATH)

    model = model_artifact["model"]
    threshold = model_artifact["threshold"]
    features = model_artifact["features"]

    return model, threshold, features


try:
    model, threshold, features = load_model()

except FileNotFoundError:
    st.error(
        "Model file not found. Please check the JNotebook folder "
        "and the model filename."
    )
    st.stop()

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# --------------------------------------------------
# 4. APPLICATION HEADER
# --------------------------------------------------

st.title("🛒 Online Shopping Purchase Predictor")

st.markdown(
    """
    Explore how visitors interact with an online shopping website
    and estimate whether their browsing session is likely to result
    in a purchase.

    Enter the details of an online shopping session below.
    The Machine Learning model will estimate the likelihood of a purchase.
    """
)

st.divider()


# --------------------------------------------------
# 5. BROWSING ACTIVITY
# --------------------------------------------------

st.subheader("1. Browsing Activity")

st.caption(
    "Provide details about the pages visited by the customer "
    "and the time spent browsing different sections of the website."
)

col1, col2, col3 = st.columns(3)

with col1:

    administrative = st.number_input(
        "Administrative pages visited",
        min_value=0,
        value=0,
        step=1
    )

    administrative_duration_minutes = st.number_input(
        "Time on administrative pages (minutes)",
        min_value=0.0,
        value=0.0,
        step=0.5
    )


with col2:

    informational = st.number_input(
        "Informational pages visited",
        min_value=0,
        value=0,
        step=1
    )

    informational_duration_minutes = st.number_input(
        "Time on informational pages (minutes)",
        min_value=0.0,
        value=0.0,
        step=0.5
    )


with col3:

    product_related = st.number_input(
        "Product pages visited",
        min_value=0,
        value=1,
        step=1
    )

    product_related_duration_minutes = st.number_input(
        "Time browsing products (minutes)",
        min_value=0.0,
        value=0.0,
        step=0.5
    )


# PageValues is an important feature in the original dataset.
page_values = st.number_input(
    "Page value",
    min_value=0.0,
    value=0.0,
    step=1.0,
    help=(
        "Page value is a dataset feature representing the average "
        "value of pages visited before completing an e-commerce transaction."
    )
)


st.divider()


# --------------------------------------------------
# 6. SESSION BEHAVIOR
# --------------------------------------------------

st.subheader("2. Session Behavior")

st.caption(
    "These details describe how visitors interact with the website "
    "during their browsing session."
)

col1, col2, col3 = st.columns(3)

with col1:

    bounce_percentage = st.slider(
        "Bounce rate (%)",
        min_value=0.0,
        max_value=100.0,
        value=0.0,
        step=0.1
    )


with col2:

    exit_percentage = st.slider(
        "Exit rate (%)",
        min_value=0.0,
        max_value=100.0,
        value=0.0,
        step=0.1
    )


with col3:

    special_day = st.select_slider(
        "Special-day proximity",
        options=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        value=0.0,
        format_func=lambda x: (
            f"{x:.1f} - "
            + (
                "Not near a special day"
                if x == 0
                else "Special day"
                if x == 1
                else "Proximity to special day"
            )
        )
    )


st.divider()


# --------------------------------------------------
# 7. VISITOR AND WEBSITE INFORMATION
# --------------------------------------------------

st.subheader("3. Visitor & Website Information")

st.caption(
    "Select the visitor category and website-related "
    "characteristics for this session."
)

col1, col2, col3 = st.columns(3)

with col1:

    month = st.selectbox(
        "Month of visit",
        [
            "Feb", "Mar", "May", "June", "Jul",
            "Aug", "Sep", "Oct", "Nov", "Dec"
        ]
    )

    visitor_type_label = st.selectbox(
        "Visitor type",
        [
            "Returning visitor",
            "New visitor",
            "Other"
        ]
    )

    visitor_mapping = {
        "Returning visitor": "Returning_Visitor",
        "New visitor": "New_Visitor",
        "Other": "Other"
    }

    visitor_type = visitor_mapping[visitor_type_label]


with col2:

    weekend_label = st.selectbox(
        "Was the visit on a weekend?",
        ["No", "Yes"]
    )

    weekend = weekend_label == "Yes"

    operating_system = st.selectbox(
        "Operating system",
        list(range(1, 9)),
        format_func=lambda x: f"OS category {x} (Code {x})"
    )

    browser = st.selectbox(
        "Browser",
        list(range(1, 14)),
        format_func=lambda x: f"Browser category {x} (Code {x})"
    )


with col3:

    region = st.selectbox(
        "Visitor region",
        list(range(1, 10)),
        format_func=lambda x: f"Region {x} (Code {x})"
    )

    traffic_type = st.selectbox(
        "Traffic source",
        list(range(1, 21)),
        format_func=lambda x: f"Traffic category {x} (Code {x})"
    )


st.divider()


# --------------------------------------------------
# 8. PURCHASE PREDICTION
# --------------------------------------------------

st.subheader("4. Purchase Prediction")

st.caption(
    "Once all session details have been entered, "
    "click the button below to generate the prediction."
)

button_col1, button_col2, button_col3 = st.columns([1, 1, 1])

with button_col2:

    predict_button = st.button(
        "🔍 Predict Purchase",
        use_container_width=True,
        type="primary"
    )


if predict_button:

    # Convert browsing durations from minutes to seconds.
    administrative_duration = (
        administrative_duration_minutes * 60
    )

    informational_duration = (
        informational_duration_minutes * 60
    )

    product_related_duration = (
        product_related_duration_minutes * 60
    )


    # Prepare input values using original dataset feature names.
    input_values = {

        "Administrative": administrative,

        "Administrative_Duration": administrative_duration,

        "Informational": informational,

        "Informational_Duration": informational_duration,

        "ProductRelated": product_related,

        "ProductRelated_Duration": product_related_duration,

        "BounceRates": bounce_percentage / 100,

        "ExitRates": exit_percentage / 100,

        "PageValues": page_values,

        "SpecialDay": special_day,

        "Month": month,

        "OperatingSystems": operating_system,

        "Browser": browser,

        "Region": region,

        "TrafficType": traffic_type,

        "VisitorType": visitor_type,

        "Weekend": weekend
    }


    # Match feature names without changing their original order.
    def normalize_feature_name(name):
        return str(name).replace("_", "").replace(" ", "").lower()


    normalized_input = {
        normalize_feature_name(key): value
        for key, value in input_values.items()
    }

    try:

        ordered_input = {
            feature: normalized_input[normalize_feature_name(feature)]
            for feature in features
        }

        input_data = pd.DataFrame([ordered_input])

        # Generate purchase probability.
        purchase_probability = model.predict_proba(
            input_data
        )[0][1]

        # Apply the selected classification threshold.
        prediction = purchase_probability >= threshold


        # ------------------------------------------
        # CENTRED PREDICTION RESULT
        # ------------------------------------------

        st.divider()

        left_space, result_col, right_space = st.columns([1, 2, 1])

        with result_col:

            st.markdown(
                "<h2 style='text-align: center;'>Purchase Prediction</h2>",
                unsafe_allow_html=True
            )

            if prediction:

                st.success(
                    "🛍️ Purchase Likely",
                    icon="✅"
                )

            else:

                st.warning(
                    "Purchase Not Likely",
                    icon="⚠️"
                )


            st.markdown(
                "<h3 style='text-align: center;'>"
                "Estimated Purchase Probability"
                "</h3>",
                unsafe_allow_html=True
            )

            st.metric(
                label="Purchase Probability",
                value=f"{purchase_probability * 100:.2f}%"
            )

            st.progress(
                float(purchase_probability)
            )

            st.caption(
                f"Classification threshold: {threshold * 100:.0f}%"
            )

            with st.expander("How to interpret this result"):

                st.write(
                    "The probability represents the model's estimated "
                    "likelihood that the visitor will make a purchase."
                )

                st.write(
                    f"The model classifies the session as "
                    f"'Purchase Likely' when the estimated probability "
                    f"is at least {threshold * 100:.0f}%."
                )

                st.write(
                    "This is a model prediction, not a guarantee "
                    "of actual customer behavior."
                )


    except Exception as e:

        st.error(
            f"Unable to generate prediction: {e}"
        )


# --------------------------------------------------
# 9. ABOUT THIS PROJECT
# --------------------------------------------------

st.divider()

with st.expander("About this project"):

    st.markdown(
        """
        **Online Shopping Purchase Predictor**

        This project uses the Online Shoppers Purchasing Intention
        dataset to explore visitor browsing behavior and estimate
        the likelihood of a purchase.

        **Machine Learning Model:** Random Forest Classifier

        **Project Objective:**
        To understand how browsing activity, visitor characteristics,
        and session behavior relate to online purchase decisions.

        **Model Evaluation:**
        Multiple classification algorithms were explored and compared
        before selecting the Random Forest model.
        """
    )


# --------------------------------------------------
# 10. DISCLAIMER
# --------------------------------------------------

with st.expander("Disclaimer"):

    st.markdown(
        """
        This application is developed for educational and portfolio
        demonstration purposes.

        Predictions are generated using a trained Machine Learning
        model and should not be treated as guaranteed customer behavior
        or actual purchase outcomes.

        The estimated probability is based on patterns learned from
        the dataset.
        """
    )



# --------------------------------------------------
# 11. PROJECT DEVELOPER - BOTTOM RIGHT
# --------------------------------------------------

st.divider()

left_space, developer_col = st.columns([3, 2])

with developer_col:

    photo_col, name_col = st.columns([0.7, 2.3])

    with photo_col:

        if PROFILE_IMAGE.exists():
            st.image(
                str(PROFILE_IMAGE),
                width=65
            )

    with name_col:

        st.markdown(
            "<div style='padding-top: 2px;'>"
            "<p style='font-size:15px; color:gray; "
            "margin-bottom:4px;'>Created By :-</p>"
            "<p style='font-size:23px; font-weight:700; "
            "margin-top:0; margin-bottom:5px;'>"
            "Sridhara Sri Sai Karthik</p>"
            "<p style='font-size:12px; color:gray;'>"
            "Machine Learning Portfolio Project</p>"
            "</div>",
            unsafe_allow_html=True
        )



# --------------------------------------------------
# 12. FOOTER
# --------------------------------------------------

st.caption(
    "Online Shoppers Purchasing Intention | "
    "Random Forest Classification"
)
