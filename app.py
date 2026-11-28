
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import base64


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

MODEL_PATH = BASE_DIR / "JNotebook" / "final_online_shoppers_model.pkl"
PROFILE_IMAGE = BASE_DIR / "assets" / "profile.jpg"
HERO_IMAGE = BASE_DIR / "assets" / "hero_banner.png"


# --------------------------------------------------
# 3. CUSTOM DESIGN AND COLOURS
# --------------------------------------------------

st.markdown(
    """
    <style>

    :root {
        --navy: #102a43;
        --teal: #0d9488;
        --teal-light: #e8f7f5;
        --ink: #183247;
        --muted: #687d8d;
    }

    /* Main application background */

    .stApp {
        background: linear-gradient(
            180deg,
            #f5f9fc 0%,
            #edf4f8 100%
        );
        color: var(--ink);
    }

    .block-container {
        max-width: 1180px;
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }

    h1, h2, h3 {
        color: var(--navy) !important;
        letter-spacing: -0.025em;
    }


    /* --------------------------------------------------
       HERO SECTION
    -------------------------------------------------- */

    .hero-image {
        width: 900px;
        max-width: 100%;
        height: 340px;
        overflow: hidden;
        border-radius: 12px;
    }

    .hero-image img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        object-position: center;
        display: block;
    }

    
    .hero-title {
        color: #102a43;
        font-size: clamp(2rem, 4vw, 3rem);
        font-weight: 850;
        line-height: 1.1;
        letter-spacing: -0.04em;
        margin: 0.8rem 0 0.5rem 0;
    }

    .hero-description {
        color: #5d7182;
        font-size: 1.02rem;
        line-height: 1.65;
        max-width: 780px;
        margin-bottom: 1rem;
    }

    .hero-tag {
        display: inline-block;
        background: #e3f5f2;
        color: #087f78;
        border: 1px solid #bde7e1;
        border-radius: 999px;
        padding: 0.35rem 0.75rem;
        font-size: 0.78rem;
        font-weight: 750;
        margin: 0.15rem 0.3rem 0.3rem 0;
    }


    /* --------------------------------------------------
       SECTION HEADINGS
    -------------------------------------------------- */

    .section-heading {
        display: flex;
        align-items: center;
        gap: 1rem;
        margin: 0.5rem 0 0.75rem 0;
    }

    .section-number {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 3rem;
        height: 3rem;
        border-radius: 13px;
        background: #e2f5f2;
        color: #087f78;
        font-weight: 875;
        font-size: 1.15rem;
        flex-shrink: 0;
    }

    .section-title {
        color: #142f45;
        font-size: 1.75rem;
        font-weight: 850;
        letter-spacing: -0.025em;
        margin: 0;
    }

    .section-description {
        color: #6b7e8e;
        font-size: 1.1rem;
        line-height: 1.8;
        margin: 0.5rem 0 2rem 4rem;
    }


    /* --------------------------------------------------
       SECTION CARDS
    -------------------------------------------------- */

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, 0.96);
        border: 1px solid #dfe8ee;
        border-radius: 18px;
        box-shadow: 0 7px 22px rgba(21, 48, 70, 0.045);
        margin-bottom: 1.2rem;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] > div {
        padding: 1.2rem;
    }



/* --------------------------------------------------
   INPUT FIELDS
-------------------------------------------------- */

/* Input labels */

div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label,
div[data-testid="stSelectSlider"] label {

    color: #29465b !important;
    font-weight: 650 !important;
    font-size: 1rem !important;
}

/* Number input values */

div[data-testid="stNumberInput"] input {

    border-radius: 10px !important;
    font-size: 1rem !important;
}

/* Selectbox text */

div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {

    border-radius: 10px !important;
    font-size: 1rem !important;
}

/* Slider displayed values */

div[data-testid="stSlider"] [data-testid="stThumbValue"] {

    font-size: 0.95rem !important;
}

        
/* --------------------------------------------------
   BUTTONS
-------------------------------------------------- */

/* Regular buttons and form submit button */

div.stButton > button,
div[data-testid="stFormSubmitButton"] button {

    background: linear-gradient(
        100deg,
        #087f82,
        #13a89e
    ) !important;

    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;

    border: none !important;
    border-radius: 12px !important;

    min-height: 3.15rem;
    font-size: 1rem !important;
    font-weight: 800 !important;

    letter-spacing: 0.01em;

    box-shadow: 0 8px 18px rgba(19, 168, 158, 0.2);

    transition: all 0.2s ease;
}

/* Keep button text and icons white */

div.stButton > button *,
div[data-testid="stFormSubmitButton"] button * {

    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* Hover state */

div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] button:hover {

    background: #087f82 !important;
    color: #ffffff !important;

    transform: translateY(-1px);

    box-shadow: 0 11px 22px rgba(19, 168, 158, 0.28);
}

/* Focus and active states */

div.stButton > button:focus,
div.stButton > button:active,
div[data-testid="stFormSubmitButton"] button:focus,
div[data-testid="stFormSubmitButton"] button:active {

    background: #087f82 !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;

    border: none !important;
    outline: 2px solid #80d8cf !important;
    outline-offset: 2px;
}


/* --------------------------------------------------
   DEVELOPER SECTION
-------------------------------------------------- */

.developer-name {
    color: #102a43;
    font-size: 1.35rem;
    font-weight: 850;
    margin: 0;
    letter-spacing: -0.02em;
}

.developer-label {
    color: #0d9488;
    font-size: 0.9rem;
    font-weight: 750;
    margin: 0 0 0.3rem 0;
}

.muted-note {
    color: #718394;
    font-size: 0.83rem;
    line-height: 1.5;
}


/* --------------------------------------------------
   EXPANDERS AND FOOTER
-------------------------------------------------- */

[data-testid="stExpander"] {
    border: 1px solid #dfe8ee;
    border-radius: 12px;
    background: #fbfdfe;
}

.footer-line {
    color: #8292a0;
    font-size: 0.78rem;
    text-align: center;
    padding-top: 0.7rem;
}


/* --------------------------------------------------
   MOBILE ADJUSTMENTS
-------------------------------------------------- */

@media (max-width: 700px) {

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .section-description {
        margin-left: 0;
    }

    .hero-title {
        font-size: 2rem;
    }

}

</style>
""",
unsafe_allow_html=True
)


# --------------------------------------------------
# 4. LOAD MODEL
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
# 5. HERO HEADER
# --------------------------------------------------

if HERO_IMAGE.exists():

    image_left, image_center, image_right = st.columns(
        [0.2, 5, 0.2]
    )

    with image_center:

        image_base64 = base64.b64encode(
            HERO_IMAGE.read_bytes()
        ).decode("utf-8")

        st.markdown(
            f"""
            <div class="hero-image">
                <img
                    src="data:image/png;base64,{image_base64}"
                    alt="Online Shopping Purchase Predictor"
                >
            </div>
            """,
            unsafe_allow_html=True
        )

else:

    st.warning(
        "Hero image not found. Please check "
        "assets/hero_banner.png."
    )


st.markdown(
    """
    <div class="hero-title">
        Online Shopping Purchase Predictor
    </div>

    <div class="hero-description">
        Explore how visitors interact with an online shopping website
        and estimate whether their browsing session is likely to result
        in a purchase. Enter the session details below to generate a
        machine-learning prediction.
    </div>

    <span class="hero-tag">🛒 E-commerce Analytics</span>
    <span class="hero-tag">🤖 Random Forest Classification</span>
    <span class="hero-tag">📊 Purchase Intention Analysis</span>
    """,
    unsafe_allow_html=True
)

st.write("")

# --------------------------------------------------
# 5A. EXAMPLE SESSION SCENARIOS
# --------------------------------------------------

st.markdown("### 🧪 Try an Example Session")

st.caption(
    "Load a sample browsing session to explore how different "
    "visitor behaviours affect the model's prediction."
)

scenarios = {

    "low": {
        "administrative": 0,
        "administrative_duration_minutes": 0.0,
        "informational": 0,
        "informational_duration_minutes": 0.0,
        "product_related": 2,
        "product_related_duration_minutes": 1.0,
        "page_values": 0.0,
        "bounce_percentage": 65.0,
        "exit_percentage": 70.0,
        "special_day": 0.0,
        "month": "Nov",
        "visitor_type_label": "New visitor",
        "weekend_label": "No",
        "operating_system": 1,
        "browser": 1,
        "region": 1,
        "traffic_type": 3
    },

    "typical": {
        "administrative": 2,
        "administrative_duration_minutes": 3.0,
        "informational": 1,
        "informational_duration_minutes": 1.0,
        "product_related": 8,
        "product_related_duration_minutes": 12.0,
        "page_values": 0.0,
        "bounce_percentage": 20.0,
        "exit_percentage": 30.0,
        "special_day": 0.2,
        "month": "Nov",
        "visitor_type_label": "Returning visitor",
        "weekend_label": "No",
        "operating_system": 2,
        "browser": 2,
        "region": 1,
        "traffic_type": 2
    },

    "high": {
        "administrative": 4,
        "administrative_duration_minutes": 8.0,
        "informational": 2,
        "informational_duration_minutes": 5.0,
        "product_related": 30,
        "product_related_duration_minutes": 45.0,
        "page_values": 0.0,
        "bounce_percentage": 5.0,
        "exit_percentage": 10.0,
        "special_day": 0.0,
        "month": "Dec",
        "visitor_type_label": "Returning visitor",
        "weekend_label": "Yes",
        "operating_system": 2,
        "browser": 2,
        "region": 1,
        "traffic_type": 2
    }
}

scenario_col1, scenario_col2, scenario_col3 = st.columns(3)

with scenario_col1:
    low_engagement = st.button(
        "🔵 Low Engagement",
        use_container_width=True
    )

with scenario_col2:
    typical_visit = st.button(
        "🟢 Typical Visit",
        use_container_width=True
    )

with scenario_col3:
    high_engagement = st.button(
        "🟠 High Engagement",
        use_container_width=True
    )

selected_scenario = None

if low_engagement:
    selected_scenario = "low"

elif typical_visit:
    selected_scenario = "typical"

elif high_engagement:
    selected_scenario = "high"


if selected_scenario:

    st.session_state["scenario_selected"] = selected_scenario

    for key, value in scenarios[selected_scenario].items():
        st.session_state[key] = value


active_scenario = st.session_state.get("scenario_selected")

if active_scenario:
    st.info(
        f"**{active_scenario.title()} Engagement scenario loaded.** "
        "You can modify the values below before predicting."
    )

    
# --------------------------------------------------
# 6. INPUT FORM
# --------------------------------------------------

with st.form("purchase_prediction_form"):


    # --------------------------------------------------
    # 6A. BROWSING ACTIVITY
    # --------------------------------------------------
    
    st.markdown(
        """
        <div class="section-heading">
            <span class="section-number">01</span>
            <span class="section-title">Browsing Activity</span>
        </div>
        <div class="section-description">
            Explore the visitor's page views and time spent browsing
            different sections of the shopping website.
        </div>
        """,
        unsafe_allow_html=True
    )

    browse_col1, browse_col2, browse_col3 = st.columns(3)

    with browse_col1:

        administrative = st.number_input(
            "Administrative pages visited",
            min_value=0,
            value=0,
            step=1,
            key="administrative"
        )

        administrative_duration_minutes = st.number_input(
            "Time on administrative pages (minutes)",
            min_value=0.0,
            value=0.0,
            step=0.5,
            key="administrative_duration_minutes"
        )

    with browse_col2:

        informational = st.number_input(
            "Informational pages visited",
            min_value=0,
            value=0,
            step=1,
            key="informational"
        )

        informational_duration_minutes = st.number_input(
            "Time on informational pages (minutes)",
            min_value=0.0,
            value=0.0,
            step=0.5,
            key="informational_duration_minutes"
        )

    with browse_col3:

        product_related = st.number_input(
            "Product pages visited",
            min_value=0,
            value=1,
            step=1,
            key="product_related"
        )

        product_related_duration_minutes = st.number_input(
            "Time browsing products (minutes)",
            min_value=0.0,
            value=0.0,
            step=0.5,
            key="product_related_duration_minutes"
        )

        page_values = st.number_input(
            "Page value",
            min_value=0.0,
            value=0.0,
            step=1.0,
            key="page_values",
            help=(
                "Page value is a dataset feature representing the average "
                "value of pages visited before completing an e-commerce "
                "transaction. If unknown, leave this at 0."
            )
        )


    # --------------------------------------------------
    # 6B. SESSION BEHAVIOR
    # --------------------------------------------------

    st.markdown(
        """
        <div class="section-heading">
            <span class="section-number">02</span>
            <span class="section-title">Session Behavior</span>
        </div>
        <div class="section-description">
            Understand visitor behaviour through bounce rate,
            exit rate and proximity to special days.
        </div>
        """,
        unsafe_allow_html=True
    )

    behavior_col1, behavior_col2, behavior_col3 = st.columns(3)

    with behavior_col1:

        bounce_percentage = st.slider(
            "Bounce rate (%)",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=0.1,
            key="bounce_percentage",
            help=(
                "Enter the bounce rate as a percentage. "
                "The application converts it to the model's 0–1 scale."
            )
        )

    with behavior_col2:

        exit_percentage = st.slider(
            "Exit rate (%)",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=0.1,
            key="exit_percentage",
            help=(
                "Enter the exit rate as a percentage. "
                "The application converts it to the model's 0–1 scale."
            )
        )

    with behavior_col3:

        special_day = st.select_slider(
            "Special-day proximity",
            options=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            value=0.0,
            key="special_day",
            format_func=lambda x: (
                f"{x:.1f} - "
                + (
                    "Not near a special day"
                    if x == 0
                    else "Special day"
                    if x == 1
                    else "Proximity to special day"
                )
            ),
            help=(
                "Indicates how close the visit was to a special day "
                "in the original dataset."
            )
        )

    # --------------------------------------------------
    # 6C. VISITOR & WEBSITE INFORMATION
    # --------------------------------------------------

    st.markdown(
        """
        <div class="section-heading">
            <span class="section-number">03</span>
            <span class="section-title">Visitor & Website Information</span>
        </div>
        <div class="section-description">
            Specify visitor type, visit timing and optional technical
            details about the browsing session.
        </div>
        """,
        unsafe_allow_html=True
    )

    visitor_col1, visitor_col2 = st.columns(2)

    with visitor_col1:

        month = st.selectbox(
            "Month of visit",
            [
                "Feb", "Mar", "May", "June", "Jul",
                "Aug", "Sep", "Oct", "Nov", "Dec"
            ],
            index=1,
            key="month"
        )

        visitor_type_label = st.selectbox(
            "Visitor type",
            [
                "Returning visitor",
                "New visitor",
                "Other"
            ],
            key="visitor_type_label"
        )

        visitor_mapping = {
            "Returning visitor": "Returning_Visitor",
            "New visitor": "New_Visitor",
            "Other": "Other"
        }

        visitor_type = visitor_mapping[visitor_type_label]

    with visitor_col2:

        weekend_label = st.selectbox(
            "Was the visit on a weekend?",
            ["No", "Yes"],
            key="weekend_label"
        )

        weekend = weekend_label == "Yes"

    with st.expander(
        "⚙️ Advanced Session Details (optional)",
        expanded=False
    ):

        st.caption(
            "These technical categories are still used by the model. "
            "If you do not know the values, you can leave the default "
            "category codes selected. Defaults are assumptions, not "
            "detected information about a real visitor."
        )

        advanced_col1, advanced_col2 = st.columns(2)

        with advanced_col1:

            operating_system = st.selectbox(
                "Operating system category",
                list(range(1, 9)),
                index=0,
                key="operating_system",
                format_func=lambda x: (
                    f"OS category {x} (Code {x})"
                )
            )

            browser = st.selectbox(
                "Browser category",
                list(range(1, 14)),
                index=0,
                key="browser",
                format_func=lambda x: (
                    f"Browser category {x} (Code {x})"
                )
            )

        with advanced_col2:

            region = st.selectbox(
                "Visitor region",
                list(range(1, 10)),
                index=0,
                key="region",
                format_func=lambda x: (
                    f"Region {x} (Code {x})"
                )
            )

            traffic_type = st.selectbox(
                "Traffic source category",
                list(range(1, 21)),
                index=0,
                key="traffic_type",
                format_func=lambda x: (
                    f"Traffic category {x} (Code {x})"
                )
            )

    # --------------------------------------------------
    # 6D. PREDICTION BUTTON
    # --------------------------------------------------

    button_col1, button_col2, button_col3 = st.columns(
        [1, 1.5, 1]
    )

    with button_col2:

        predict_button = st.form_submit_button(
            "🛒  Predict Purchase",
            use_container_width=True
        )


# --------------------------------------------------
# 7. PURCHASE PREDICTION
# --------------------------------------------------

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

    # Prepare values using original dataset feature names.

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

    # Match feature names without changing model feature order.

    def normalize_feature_name(name):

        return (
            str(name)
            .replace("_", "")
            .replace(" ", "")
            .lower()
        )

    normalized_input = {
        normalize_feature_name(key): value
        for key, value in input_values.items()
    }

    try:

        ordered_input = {
            feature: normalized_input[
                normalize_feature_name(feature)
            ]
            for feature in features
        }

        input_data = pd.DataFrame([ordered_input])

        # Generate purchase probability.

        purchase_probability = float(
            model.predict_proba(input_data)[0][1]
        )

        # Apply the trained classification threshold.

        prediction = purchase_probability >= threshold

        # --------------------------------------------------
        # 7A. DISPLAY PREDICTION RESULT
        # --------------------------------------------------

        st.write("")
        st.markdown("---")

        st.markdown("## 04 | Purchase Prediction")

        st.caption(
            "The model's estimated purchase likelihood for the "
            "session details entered above."
        )

        result_left, result_col, result_right = st.columns(
            [1, 2, 1]
        )

        with result_col:

            with st.container(border=True):

                st.caption("PREDICTION RESULT")

                if prediction:

                    st.success(
                        "🛍️ Purchase Likely",
                        icon="✅"
                    )

                else:

                    st.warning(
                        "⚠️ Purchase Not Likely"
                    )

                # Probability display using native Streamlit.
                # This avoids the HTML rendering issue.

                st.markdown(
                    "### Estimated Purchase Probability"
                )

                st.markdown(
                    f"## {purchase_probability * 100:.2f}%"
                )

                st.progress(purchase_probability)

                st.caption(
                    f"Classification threshold: "
                    f"{threshold * 100:.0f}%"
                )


        # --------------------------------------------------
        # 7B. RESULT INTERPRETATION
        # --------------------------------------------------

        st.write("")

        with st.expander(
            "How to interpret this result",
            expanded=True
        ):

            st.markdown("### 1. Understanding the probability")

            st.write(
                f"The model estimates a {purchase_probability * 100:.2f}% "
                "likelihood of purchase for the entered session, based "
                "on patterns learned from historical shopping data."
            )

            st.markdown("### 2. Classification threshold")

            st.write(
                f"The classification threshold is {threshold * 100:.0f}%. "
                "Probabilities at or above this value are classified as "
                "Purchase Likely; lower probabilities are classified as "
                "Purchase Not Likely."
            )

            st.markdown("### 3. Factors influencing the prediction")

            st.write(
                "The model considers browsing activity, time spent on "
                "pages, page value, bounce and exit rates, special-day "
                "proximity, visitor type, visit timing and technical "
                "website details."
            )

            st.markdown("### 4. Important note")

            st.write(
                "A higher probability indicates a stronger estimated "
                "likelihood of purchase, but it does not guarantee an "
                "actual purchase. The threshold changes the classification, "
                "not the probability."
            )

            st.info(
                "This is a machine-learning estimate based on historical "
                "data. Actual customer behaviour may differ."
            )


    except Exception as e:

        st.error(
            f"Unable to generate prediction: {e}"
        )


# --------------------------------------------------
# 8. ABOUT THIS PROJECT
# --------------------------------------------------

st.write("")
st.markdown("---")

about_col, disclaimer_col = st.columns(2)


with about_col:

    with st.expander("📘 About this project"):

        st.markdown(
            """
            **Online Shopping Purchase Predictor**

            This project uses the Online Shoppers Purchasing Intention
            dataset to explore visitor browsing behaviour and estimate
            the likelihood of a purchase.

            **Machine Learning Model:** Random Forest Classifier

            **Project Objective:**

            To understand how browsing activity, visitor characteristics
            and session behaviour relate to online purchase decisions.

            Multiple classification algorithms were explored and compared
            before selecting the Random Forest model.
            """
        )


# --------------------------------------------------
# 9. DISCLAIMER
# --------------------------------------------------

with disclaimer_col:

    with st.expander("ℹ️ Disclaimer"):

        st.markdown(
            """
            This application is developed for educational and portfolio
            demonstration purposes.

            Predictions are generated using a trained Machine Learning
            model and should not be treated as guaranteed customer
            behaviour or actual purchase outcomes.

            The estimated probability is based on patterns learned
            from the dataset.
            """
        )


# --------------------------------------------------
# 10. PROJECT DEVELOPER
# --------------------------------------------------

st.write("")
st.markdown("---")

left_space, developer_col = st.columns([1.2, 1])

with developer_col:

    photo_col, name_col = st.columns([0.75, 2.5])

    with photo_col:

        if PROFILE_IMAGE.exists():

            st.image(
                str(PROFILE_IMAGE),
                width=75
            )

    with name_col:

        st.markdown("**Created By :-**")

        st.markdown(
            "### Sridhara Sri Sai Karthik"
        )

        st.caption(
            "Machine Learning Portfolio Project"
        )


# --------------------------------------------------
# 11. FOOTER
# --------------------------------------------------

st.markdown(
    """
    <div class="footer-line">
        Online Shoppers Purchasing Intention |
        Random Forest Classification
    </div>
    """,
    unsafe_allow_html=True
)
