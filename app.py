import json
import html
from pathlib import Path
from datetime import datetime

import pandas as pd
import streamlit as st

from restaurant_utils import (
    BAND_LABELS,
    make_features,
    make_user_row,
    predict_band,
    recommend_restaurants,
    round10,
    round50,
    scale_for_group,
    train_final_models,
)


# =========================================================
# CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="BiteBudget | Restaurant Intelligence",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE = Path(__file__).parent
DATA_FILE = BASE / "data" / "restaurants_clean.csv"
META_FILE = BASE / "models" / "meta.json"


# =========================================================
# SESSION STATE
# =========================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background: #000000;
    color: #FFF078;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: rgb(0, 0, 0);
    border-right: 1px solid #9E190B;
}

section[data-testid="stSidebar"] * {
    color: #FFF078;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: rgba(255, 240, 120, 0.06);
    border-radius: 9px;
    padding: 8px;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: linear-gradient(90deg, rgba(90, 10, 4, 0.55), rgba(232, 93, 4, 0.25));
}

/* Brand */
.brand {
    font-size: 27px;
    font-weight: 900;
    background: linear-gradient(90deg, #9E190B, #E85D04);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -1px;
}

.brand-caption {
    color: rgb(255, 240, 120);
    font-size: 11px;
    letter-spacing: 2px;
    margin-top: -4px;
}

/* Hero */
.hero {
    background:
        radial-gradient(circle at 90% 20%, rgba(232, 93, 4, 0.24), transparent 35%),
        linear-gradient(130deg, rgba(90, 10, 4, 0.75), rgba(208, 60, 4, 0.25), rgb(0, 0, 0));
    border: 1px solid #B8290E;
    border-radius: 22px;
    padding: 38px;
    margin-bottom: 28px;
}

.hero-tag {
    color: #E85D04;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
}

.hero h1 {
    font-size: clamp(32px, 5vw, 52px);
    color: #FFF078;
    line-height: 1.15;
    margin: 15px 0;
    font-weight: 850;
}

.hero h1 span {
    background: linear-gradient(90deg, #B8290E, #E85D04);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p {
    color: rgb(255, 240, 120);
    max-width: 650px;
    line-height: 1.8;
    font-size: 15px;
}

/* Headings */
.section-kicker {
    color: #E85D04;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 8px;
}

.section-heading {
    color: #FFF078;
    font-size: 28px;
    font-weight: 800;
}

.section-description {
    color: rgb(255, 240, 120);
    font-size: 14px;
    margin-bottom: 22px;
}

/* Containers and metrics */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(145deg, rgba(90, 10, 4, 0.35), rgba(232, 93, 4, 0.08));
    border: 1px solid #9E190B;
    border-radius: 16px;
}

div[data-testid="stMetric"] {
    background: linear-gradient(135deg, rgba(90, 10, 4, 0.5), rgba(232, 93, 4, 0.14));
    border: 1px solid #B8290E;
    border-radius: 13px;
    padding: 18px;
}

div[data-testid="stMetricLabel"] {
    color: #FFF078 !important;
}

div[data-testid="stMetricValue"] {
    color: #E85D04 !important;
    font-weight: 850;
}

/* Inputs */
.stSelectbox label,
.stMultiSelect label,
.stSlider label,
.stNumberInput label,
.stRadio label,
.stCheckbox label {
    color: #FFF078 !important;
    font-weight: 600;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: #000000;
    border-color: #9E190B;
    border-radius: 9px;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #8C1007, #E85D04);
    color: #FFF078 !important;
    border: none;
    border-radius: 10px;
    min-height: 46px;
    font-weight: 850;
    transition: 0.2s ease;
}

.stButton > button p {
    color: #FFF078 !important;
    font-weight: 850;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #5A0A04, #D03C04);
    color: #FFF078 !important;
    border: none;
    transform: translateY(-2px);
    box-shadow: 0 5px 18px rgba(232, 93, 4, 0.32);
}

.stButton > button:hover p {
    color: #FFF078 !important;
}

/* Prediction result */
.price-result {
    background: linear-gradient(130deg, rgba(90, 10, 4, 0.72), rgba(232, 93, 4, 0.22), rgb(0, 0, 0));
    border: 1px solid #E85D04;
    border-radius: 17px;
    padding: 25px;
    margin: 18px 0;
}

.price-label {
    color: rgb(255, 240, 120);
    font-size: 12px;
    font-weight: 700;
}

.price-value {
    color: #E85D04;
    font-size: 38px;
    font-weight: 900;
    margin-top: 8px;
}

.price-subtitle {
    color: rgb(255, 240, 120);
    font-size: 12px;
    margin-top: 8px;
}

/* Restaurant cards */
.restaurant-card {
    background: linear-gradient(145deg, rgba(90, 10, 4, 0.35), rgba(232, 93, 4, 0.08));
    border: 1px solid #9E190B;
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 14px;
    transition: 0.2s ease;
}

.restaurant-card:hover {
    border-color: #E85D04;
}

.restaurant-name {
    color: #FFF078;
    font-size: 18px;
    font-weight: 800;
}

.restaurant-location {
    color: rgb(255, 240, 120);
    font-size: 12px;
    margin: 7px 0 13px;
}

.restaurant-price {
    color: #E85D04;
    font-size: 25px;
    font-weight: 900;
}

.restaurant-meta {
    color: rgb(255, 240, 120);
    font-size: 12px;
    line-height: 1.9;
}

.restaurant-tag {
    display: inline-block;
    background: linear-gradient(90deg, rgba(90, 10, 4, 0.55), rgba(232, 93, 4, 0.25));
    border: 1px solid #D03C04;
    color: #E85D04;
    border-radius: 20px;
    padding: 5px 10px;
    font-size: 11px;
    margin-top: 9px;
}

.info-panel {
    background: linear-gradient(90deg, rgba(90, 10, 4, 0.42), rgba(232, 93, 4, 0.08));
    border-left: 3px solid #E85D04;
    border-radius: 9px;
    padding: 16px;
    color: rgb(255, 240, 120);
    font-size: 13px;
    line-height: 1.8;
    margin: 14px 0;
}

.app-footer {
    border-top: 1px solid #9E190B;
    padding-top: 24px;
    margin-top: 55px;
    text-align: center;
    color: rgb(255, 240, 120);
    font-size: 12px;
}

.app-footer span {
    color: #E85D04;
    font-weight: 850;
}

.tiny-credit {
    font-size: 10px;
    color: rgb(255, 240, 120);
    margin-top: 6px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #9E190B;
    border-radius: 10px;
    overflow: hidden;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD MODELS
# =========================================================

@st.cache_resource(show_spinner="Loading restaurant intelligence engine...")
def load_everything():
    df = pd.read_csv(DATA_FILE)
    meta = json.loads(META_FILE.read_text())
    reg, clf = train_final_models(df, meta)
    return df, meta, reg, clf


if not DATA_FILE.exists() or not META_FILE.exists():
    st.error(
        "Missing data/restaurants_clean.csv or models/meta.json. "
        "Please run your training notebook first."
    )
    st.stop()

try:
    df, meta, reg_model, clf_model = load_everything()
except Exception as e:
    st.error(f"Could not load project data: {e}")
    st.stop()

vocab = meta["cuisine_vocab"]
opts = meta["options"]
band_text = meta["band_text"]
mae = meta["reg_mae"]


# =========================================================
# HISTORY HELPER
# =========================================================

def add_history(entry):
    entry["timestamp"] = datetime.now().strftime("%d %b %Y, %I:%M %p")
    st.session_state.history.insert(0, entry)


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown('<div class="brand">🍽️ BiteBudget</div>',
                unsafe_allow_html=True)

    st.markdown(
        '<div class="brand-caption">RESTAURANT INTELLIGENCE</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.caption("MAIN MENU")

    page = st.radio(
        "Navigate",
        [
            "🏠 Dashboard",
            "💰 Price Prediction",
            "🍴 Restaurant Finder",
            "🕘 History",
            "📊 Model Insights"
        ],
        key="navigation",
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("**PROJECT OVERVIEW**")

    st.markdown(
        f"""
        <div style="font-size:13px;line-height:2;color:rgb(255, 240, 120);">
        🍽️ {meta['n_restaurants']:,} Restaurants<br>
        📍 Bangalore<br>
        🤖 Machine Learning Powered<br>
        📈 Regression + Classification
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.caption("BiteBudget v1.0")
    st.caption("Built with Python & Streamlit")
    st.markdown('<div class="tiny-credit">Built by P Varshith Naga</div>', unsafe_allow_html=True)


# =========================================================
# COMMON HERO
# =========================================================

def show_hero(title, subtitle, kicker):
    st.markdown(f"""
    <div class="hero">
        <div class="hero-tag">{kicker}</div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# DASHBOARD
# =========================================================

if page == "🏠 Dashboard":

    show_hero(
        "Eat Better.<br><span>Spend Smarter.</span>",
        "Discover restaurants across Bangalore, estimate your dining expenses "
        "and find the perfect restaurant for your budget.",
        "✦ SMART DINING INTELLIGENCE"
    )

    st.markdown("### Your restaurant intelligence dashboard")

    c1, c2, c3 = st.columns(3)

    c1.metric("Restaurants in dataset", f"{meta['n_restaurants']:,}")
    c2.metric("Predictions made", len([
        x for x in st.session_state.history
        if x["type"] == "Price Prediction"
    ]))
    c3.metric("Restaurant searches", len([
        x for x in st.session_state.history
        if x["type"] == "Restaurant Search"
    ]))

    st.markdown("---")
    st.markdown("### What would you like to do today?")

    c1, c2 = st.columns(2)

    with c1:
        with st.container(border=True):
            st.markdown("### 💰 Price Prediction")
            st.write("Estimate your restaurant expenses for any group size.")
            if st.button("Open Price Predictor", use_container_width=True):
                st.session_state.navigation = "💰 Price Prediction"
                st.rerun()

    with c2:
        with st.container(border=True):
            st.markdown("### 🍴 Restaurant Finder")
            st.write("Discover restaurants matching your budget and preferences.")
            if st.button("Find Restaurants", use_container_width=True):
                st.session_state.navigation = "🍴 Restaurant Finder"
                st.rerun()

    st.markdown("### Recent activity")

    if st.session_state.history:
        recent = pd.DataFrame(st.session_state.history[:5])
        st.dataframe(recent, use_container_width=True, hide_index=True)
    else:
        st.info("Your recent activity will appear here.")


# =========================================================
# PRICE PREDICTION
# =========================================================

elif page == "💰 Price Prediction":

    show_hero(
        "Predict Your<br><span>Dining Budget.</span>",
        "Choose your restaurant preferences and discover how much "
        "your dining experience could cost.",
        "01 / PRICE INTELLIGENCE"
    )

    with st.container(border=True):

        st.markdown("### Tell us about your dining preferences")

        c1, c2 = st.columns(2)

        with c1:

            area = st.selectbox("📍 Restaurant area", opts["areas"])

            rtype = st.selectbox(
                "🏢 Restaurant type",
                opts["restaurant_types"],
                index=(
                    opts["restaurant_types"].index("Casual Dining")
                    if "Casual Dining" in opts["restaurant_types"] else 0
                )
            )

            veg = st.radio(
                "🥗 Food preference",
                ["Non-Veg", "Veg"],
                horizontal=True
            )

        with c2:

            cuisines = st.multiselect(
                "🍜 Select cuisines",
                opts["cuisines"],
                default=["North Indian"] if "North Indian" in opts["cuisines"] else []
            )

            rating = st.slider(
                "⭐ Expected restaurant rating",
                3.0, 5.0, 4.2, 0.1
            )

            persons = st.number_input(
                "👥 Number of people",
                1, 50, 2
            )

        predict = st.button(
            "✨ PREDICT DINING COST",
            type="primary",
            use_container_width=True
        )

    if predict:

        if not cuisines:
            st.warning("Please select at least one cuisine.")
        else:

            try:
                row = make_user_row(area, rating, cuisines, rtype, veg)
                feats = make_features(row, vocab)

                price = round50(float(reg_model.predict(feats)[0]))
                band = predict_band(clf_model, feats)[0]

                result = scale_for_group(price, persons, mae)

                st.markdown("### Your personalized prediction")

                a, b, c = st.columns(3)

                a.metric("Price for two", f"₹ {price:,.0f}")
                b.metric("Per person", f"₹ {result['per_person']:,.0f}")
                c.metric("Total for group", f"₹ {result['total']:,.0f}")

                st.markdown(f"""
                <div class="price-result">
                    <div class="price-label">ESTIMATED DINING EXPENSE</div>
                    <div class="price-value">₹ {result['total']:,.0f}</div>
                    <div class="price-subtitle">
                        Estimated range: ₹ {round10(result['low']):,.0f}
                        – ₹ {round10(result['high']):,.0f}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.info(f"Price category: {band} — {band_text[band]}")

                table = pd.DataFrame([
                    {
                        "People": n,
                        "Per person (₹)": int(
                            scale_for_group(price, n)["per_person"]
                        ),
                        "Total (₹)": int(
                            scale_for_group(price, n)["total"]
                        )
                    }
                    for n in [1, 2, 3, 4, 5, 6, 8, 10]
                ])

                st.markdown("### Group size comparison")
                st.dataframe(table, use_container_width=True, hide_index=True)

                st.session_state.last_prediction = {
                    "price": price,
                    "persons": persons,
                    "total": result["total"]
                }

                add_history({
                    "type": "Price Prediction",
                    "details": f"{area} | {', '.join(cuisines)}",
                    "budget": f"₹ {result['total']:,.0f}",
                    "result": str(band)
                })

                st.success("Prediction saved to your history.")

            except Exception as e:
                st.error(f"Prediction failed: {e}")


# =========================================================
# RESTAURANT FINDER
# =========================================================

elif page == "🍴 Restaurant Finder":

    show_hero(
        "Find Your Perfect<br><span>Restaurant.</span>",
        "Set your budget, choose your preferences and discover "
        "restaurants that match your dining plans.",
        "02 / SMART RESTAURANT DISCOVERY"
    )

    with st.container(border=True):

        st.markdown("### 💳 Your dining budget")

        c1, c2 = st.columns(2)

        with c1:
            budget = st.number_input(
                "Total group budget (₹)",
                100, 100000, 3000, 100
            )

        with c2:
            persons = st.number_input(
                "Number of people",
                1, 50, 4
            )

        st.markdown(f"""
        <div class="price-result">
            <div class="price-label">YOUR AVAILABLE BUDGET</div>
            <div class="price-value">₹ {budget:,.0f}</div>
            <div class="price-subtitle">
                ₹ {round10(budget / persons):,.0f} per person
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 🎯 Restaurant preferences")

        c1, c2 = st.columns(2)

        with c1:
            areas = st.multiselect("📍 Preferred areas", opts["areas"])
            types = st.multiselect("🏢 Restaurant types", opts["restaurant_types"])
            veg_only = st.checkbox("🥗 Vegetarian restaurants only")

        with c2:
            cuisines = st.multiselect("🍜 Preferred cuisines", opts["cuisines"])
            strict = st.checkbox("Only show restaurants serving selected cuisines")
            min_rating = st.slider("⭐ Minimum rating", 3.0, 5.0, 4.0, 0.1)

        with st.expander("Advanced filters"):
            floor = st.slider("Minimum budget utilization", 0.0, 1.0, 0.5, 0.05)
            top_n = st.slider("Number of recommendations", 3, 30, 10)

        search = st.button(
            "🔎 FIND MY RESTAURANTS",
            type="primary",
            use_container_width=True
        )

    if search:

        try:
            results = recommend_restaurants(
                df,
                total_budget=budget,
                persons=persons,
                areas=areas or None,
                cuisines=cuisines or None,
                types=types or None,
                veg_only=veg_only,
                min_rating=min_rating,
                strict_cuisine=strict,
                budget_floor=floor,
                top_n=top_n
            )

            if results.empty:
                st.warning("No restaurants match these preferences. Try adjusting your filters.")

            else:

                st.markdown("### Your recommended restaurants")
                st.success(f"Found {len(results)} matching restaurants.")

                for _, item in results.iterrows():

                    name = html.escape(str(item["name"]))
                    area = html.escape(str(item["area"]))
                    cuisine = html.escape(str(item["cuisine"]))
                    rtype = html.escape(str(item["restaurant_type"]))
                    value = html.escape(str(item["value_tag"]))

                    st.markdown(f"""
                    <div class="restaurant-card">
                        <div class="restaurant-name">🍽️ {name}</div>
                        <div class="restaurant-location">
                            📍 {area} | {rtype}
                        </div>
                        <div class="restaurant-price">
                            ₹ {float(item['est_total_bill']):,.0f}
                        </div>
                        <div class="restaurant-meta">
                            Estimated total for {persons} people<br>
                            ₹ {float(item['est_per_person']):,.0f} per person<br>
                            ⭐ {float(item['rating']):.1f}/5<br>
                            🍜 {cuisine}
                        </div>
                        <span class="restaurant-tag">{value}</span>
                    </div>
                    """, unsafe_allow_html=True)

                add_history({
                    "type": "Restaurant Search",
                    "details": f"{len(results)} matches | {', '.join(areas) if areas else 'All areas'}",
                    "budget": f"₹ {budget:,.0f}",
                    "result": str(results.iloc[0]["name"])
                })

                st.success("Restaurant search saved to your history.")

        except Exception as e:
            st.error(f"Recommendation failed: {e}")


# =========================================================
# HISTORY
# =========================================================

elif page == "🕘 History":

    show_hero(
        "Your Dining<br><span>Activity History.</span>",
        "Review your previous price predictions and restaurant discoveries.",
        "03 / YOUR ACTIVITY"
    )

    history = st.session_state.history

    predictions = [x for x in history if x["type"] == "Price Prediction"]
    searches = [x for x in history if x["type"] == "Restaurant Search"]

    c1, c2, c3 = st.columns(3)

    c1.metric("Total activities", len(history))
    c2.metric("Price predictions", len(predictions))
    c3.metric("Restaurant searches", len(searches))

    st.markdown("---")

    if not history:

        st.info(
            "No history available yet. Make a price prediction or "
            "search for restaurants to see your activity here."
        )

    else:

        st.markdown("### Recent activities")

        history_df = pd.DataFrame(history)

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download history as CSV",
            data=csv,
            file_name="bitebudget_history.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.markdown("---")

        if st.button("🗑️ Clear all history"):
            st.session_state.history = []
            st.rerun()

    st.markdown("""
    <div class="info-panel">
        History is currently stored in your active Streamlit session.
        It will reset when the session or runtime is restarted.
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# MODEL INSIGHTS
# =========================================================

elif page == "📊 Model Insights":

    show_hero(
        "Understand the<br><span>Intelligence Behind It.</span>",
        "Explore the regression and classification models, "
        "performance metrics and methodology.",
        "04 / MACHINE LEARNING INSIGHTS"
    )

    base = meta["baseline"]

    st.markdown("### Regression — Price prediction")

    a, b = st.columns(2)
    a.metric("Baseline MAE", f"₹ {base['MAE']:,.0f}")
    b.metric("Baseline R²", f"{base['R2']:.3f}")

    reg_df = pd.DataFrame(meta["regression_results"]).round(3)

    st.dataframe(reg_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    st.markdown("### Classification — Price categories")

    clf_df = pd.DataFrame(meta["classification_results"]).round(3)

    st.dataframe(clf_df, use_container_width=True, hide_index=True)

    st.markdown("### Price categories")

    for band in BAND_LABELS:
        st.markdown(f"""
        <div class="info-panel">
            <strong>{html.escape(str(band))}</strong><br>
            {html.escape(str(band_text[band]))}
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### How BiteBudget works")

    with st.expander("Dataset and preprocessing"):
        st.write("""
        Restaurant data includes area, rating, cuisines, restaurant type,
        vegetarian preference and price for two people.
        """)

    with st.expander("Regression"):
        st.write("Regression models estimate the restaurant price for two people.")
        st.latex(r"Total = PriceForTwo \times \frac{Persons}{2}")

    with st.expander("Classification"):
        st.write("Classification predicts a restaurant price segment.")

    with st.expander("Recommendation engine"):
        st.write("""
        The recommendation engine filters restaurants using budget,
        area, cuisine, restaurant type, food preference and rating.
        """)

    with st.expander("Project limitations"):
        st.write("""
        Predictions are estimates based on the collected dataset.
        Actual restaurant prices and bills may change.
        Group-size calculations assume proportional spending.
        """)


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="app-footer">
    <span>🍽️ BITEBUDGET</span><br><br>
    Smart Restaurant Price Prediction & Recommendation System<br>
    Built with Python · Pandas · Scikit-learn · Streamlit
    <div class="tiny-credit">Built by P Varshith Naga</div>
</div>
""", unsafe_allow_html=True)