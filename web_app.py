from datetime import datetime
import html
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart Expense Categorization | AI/ML Tracker",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Constants & Category Metadata
# ---------------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "expense_model.pkl")

CATEGORY_META = {
    "Food": {"icon": "🍽️", "color": "#a855f7", "desc": "Meals, groceries, coffee & dining"},
    "Travel": {"icon": "🚗", "color": "#6366f1", "desc": "Fuel, bus, train, cab & flights"},
    "Shopping": {"icon": "🛍️", "color": "#ec4899", "desc": "Clothes, shoes, bags & accessories"},
    "Bills": {"icon": "⚡", "color": "#f59e0b", "desc": "Electricity, water, internet & recharge"},
    "Medical": {"icon": "💊", "color": "#10b981", "desc": "Medicine, pharmacy, tests & doctor"},
    "Entertainment": {"icon": "🎬", "color": "#c084fc", "desc": "Movies, OTT, games & concerts"},
}

DEFAULT_CATEGORY_META = {"icon": "📌", "color": "#8b5cf6", "desc": "Predicted expense category"}


# ---------------------------------------------------------------------------
# Load Trained ML Model (Preserves Existing Pickle Pipeline)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_ml_model():
    """Load the pre-trained Scikit-learn expense categorization pipeline."""
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


def predict_expense_category(model, expense_text: str):
    """Predict category and confidence percentage using the trained ML model."""
    predicted_category = str(model.predict([expense_text])[0])
    confidence_pct = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([expense_text])[0]
        confidence_pct = float(max(probabilities) * 100.0)
    return predicted_category, confidence_pct


# ---------------------------------------------------------------------------
# Custom Dark Glassmorphism CSS Styling
# ---------------------------------------------------------------------------
def inject_custom_css():
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg-primary: #050814;
    --bg-secondary: #0b1120;
    --glass-bg: rgba(15, 23, 42, 0.68);
    --glass-bg-hover: rgba(24, 34, 58, 0.85);
    --border-violet: rgba(139, 92, 246, 0.28);
    --border-violet-bright: rgba(168, 85, 247, 0.65);
    --accent-purple: #8b5cf6;
    --accent-violet: #a855f7;
    --text-primary: #f8fafc;
    --text-secondary: #94a3b8;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

/* Main dark navy & obsidian gradient canvas */
.stApp {
    background:
        radial-gradient(circle at 12% 10%, rgba(124, 58, 237, 0.18) 0%, transparent 38%),
        radial-gradient(circle at 88% 18%, rgba(168, 85, 247, 0.14) 0%, transparent 35%),
        radial-gradient(circle at 50% 90%, rgba(76, 29, 149, 0.16) 0%, transparent 45%),
        linear-gradient(160deg, #04060e 0%, #090e1d 48%, #0d1226 100%);
    color: var(--text-primary);
}

/* Sidebar dark glass styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(8, 12, 26, 0.96) 0%, rgba(13, 18, 38, 0.98) 100%);
    border-right: 1px solid var(--border-violet);
}

[data-testid="stSidebar"] * {
    color: var(--text-primary);
}

/* Top header bar transparency */
header[data-testid="stHeader"] {
    background: rgba(5, 8, 20, 0.65);
    backdrop-filter: blur(10px);
}

/* Animations */
@keyframes fadeInUp {
    from {
        opacity: 0;
        transform: translateY(10px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

/* Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, rgba(17, 24, 39, 0.85) 0%, rgba(30, 27, 75, 0.72) 55%, rgba(46, 16, 101, 0.65) 100%);
    border: 1px solid rgba(167, 139, 250, 0.35);
    border-radius: 20px;
    padding: 1.75rem 2rem;
    margin-bottom: 1.5rem;
    backdrop-filter: blur(16px);
    box-shadow: 0 12px 35px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    animation: fadeInUp 0.5s ease-out;
}

.hero-badge {
    display: inline-block;
    background: linear-gradient(90deg, rgba(124, 58, 237, 0.35), rgba(168, 85, 247, 0.35));
    border: 1px solid rgba(192, 132, 252, 0.45);
    color: #e9d5ff;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 0.3rem 0.85rem;
    border-radius: 999px;
    margin-bottom: 0.75rem;
}

.hero-title {
    font-size: 2.15rem;
    font-weight: 800;
    margin: 0 0 0.4rem 0;
    background: linear-gradient(90deg, #ffffff 0%, #ddd6fe 50%, #c084fc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.2;
}

.hero-subtitle {
    color: #cbd5e1;
    font-size: 1rem;
    margin: 0;
    line-height: 1.5;
}

/* Glassmorphism Metric Cards */
.kpi-card {
    background: var(--glass-bg);
    border: 1px solid var(--border-violet);
    border-radius: 16px;
    padding: 1.25rem 1.35rem;
    backdrop-filter: blur(14px);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
    animation: fadeInUp 0.45s ease-out;
    height: 100%;
}

.kpi-card:hover {
    transform: translateY(-4px);
    border-color: var(--border-violet-bright);
    box-shadow: 0 12px 30px rgba(124, 58, 237, 0.22);
    background: var(--glass-bg-hover);
}

.kpi-label {
    color: #94a3b8;
    font-size: 0.82rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.5rem;
}

.kpi-value {
    font-size: 1.75rem;
    font-weight: 800;
    background: linear-gradient(90deg, #f8fafc 0%, #c4b5fd 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.25rem;
}

.kpi-sub {
    color: #a78bfa;
    font-size: 0.8rem;
    font-weight: 500;
}

/* Section Headers */
.section-header {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    font-size: 1.25rem;
    font-weight: 700;
    color: #f8fafc;
    margin: 1.2rem 0 0.85rem 0;
    padding-bottom: 0.45rem;
    border-bottom: 1px solid rgba(139, 92, 246, 0.22);
}

/* Category Summary Cards */
.cat-card {
    background: var(--glass-bg);
    border: 1px solid rgba(139, 92, 246, 0.22);
    border-radius: 14px;
    padding: 1rem 1.15rem;
    backdrop-filter: blur(12px);
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
    margin-bottom: 0.75rem;
}

.cat-card:hover {
    transform: translateY(-3px);
    border-color: rgba(168, 85, 247, 0.55);
    box-shadow: 0 10px 24px rgba(124, 58, 237, 0.18);
}

.cat-card-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.45rem;
}

.cat-name {
    font-weight: 700;
    font-size: 0.98rem;
    color: #f8fafc;
}

.cat-amount {
    font-weight: 700;
    font-size: 1rem;
    color: #c4b5fd;
}

.cat-meta {
    display: flex;
    justify-content: space-between;
    font-size: 0.78rem;
    color: #94a3b8;
    margin-bottom: 0.5rem;
}

.cat-bar-bg {
    width: 100%;
    height: 6px;
    background: rgba(148, 163, 184, 0.14);
    border-radius: 999px;
    overflow: hidden;
}

.cat-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.4s ease;
}

/* Glass Container Card for Prediction / Empty States */
.glass-panel {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(139, 92, 246, 0.3);
    border-radius: 16px;
    padding: 1.25rem 1.5rem;
    backdrop-filter: blur(14px);
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.35);
    margin-bottom: 1rem;
    animation: fadeInUp 0.4s ease-out;
}

.prediction-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.35rem 0.9rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.9rem;
    background: linear-gradient(90deg, rgba(124, 58, 237, 0.32), rgba(168, 85, 247, 0.32));
    border: 1px solid rgba(192, 132, 252, 0.5);
    color: #f3e8ff;
}

/* Inputs & Widgets Dark Overrides */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div,
div[data-testid="stNumberInput"] > div > div {
    background-color: rgba(15, 23, 42, 0.85) !important;
    border: 1px solid rgba(139, 92, 246, 0.32) !important;
    border-radius: 10px !important;
    color: #f8fafc !important;
}

div[data-baseweb="input"] input,
div[data-testid="stNumberInput"] input {
    color: #f8fafc !important;
}

div[data-baseweb="input"] > div:focus-within,
div[data-baseweb="select"] > div:focus-within {
    border-color: #a855f7 !important;
    box-shadow: 0 0 0 2px rgba(168, 85, 247, 0.25) !important;
}

label, .stMarkdown p {
    color: #e2e8f0;
}

/* Primary & Secondary Buttons */
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #7c3aed 0%, #9333ea 55%, #a855f7 100%) !important;
    color: #ffffff !important;
    border: 1px solid rgba(216, 180, 254, 0.35) !important;
    border-radius: 11px !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.2rem !important;
    transition: transform 0.2s ease, box-shadow 0.2s ease !important;
    box-shadow: 0 6px 18px rgba(124, 58, 237, 0.35) !important;
}

.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 24px rgba(147, 51, 234, 0.5) !important;
}

.stButton > button[kind="secondary"],
.stButton > button[data-testid="stBaseButton-secondary"],
.stDownloadButton > button {
    background: rgba(30, 27, 75, 0.65) !important;
    color: #e9d5ff !important;
    border: 1px solid rgba(139, 92, 246, 0.38) !important;
    border-radius: 11px !important;
    font-weight: 600 !important;
    transition: transform 0.2s ease, border-color 0.2s ease, background 0.2s ease !important;
}

.stButton > button[kind="secondary"]:hover,
.stButton > button[data-testid="stBaseButton-secondary"]:hover,
.stDownloadButton > button:hover {
    transform: translateY(-2px);
    background: rgba(76, 29, 149, 0.65) !important;
    border-color: #c084fc !important;
    color: #ffffff !important;
}

/* Tabs Styling */
button[data-baseweb="tab"] {
    background: rgba(15, 23, 42, 0.55) !important;
    border-radius: 10px 10px 0 0 !important;
    color: #cbd5e1 !important;
    font-weight: 600 !important;
    padding: 0.6rem 1.15rem !important;
    border: 1px solid transparent !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, rgba(124, 58, 237, 0.32), rgba(168, 85, 247, 0.22)) !important;
    color: #ffffff !important;
    border-color: rgba(168, 85, 247, 0.45) !important;
}

/* Native Streamlit Metric fallback styling */
[data-testid="stMetric"] {
    background: var(--glass-bg);
    padding: 1rem 1.25rem;
    border-radius: 14px;
    border: 1px solid var(--border-violet);
}

/* Sidebar category badge */
.sidebar-cat-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.5rem 0.75rem;
    border-radius: 10px;
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(139, 92, 246, 0.2);
    margin-bottom: 0.45rem;
    font-size: 0.88rem;
}
</style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def init_session_state():
    if "expenses" not in st.session_state:
        st.session_state.expenses = []
    if "last_prediction" not in st.session_state:
        st.session_state.last_prediction = None
    if "confirm_reset" not in st.session_state:
        st.session_state.confirm_reset = False
    if "flash_message" not in st.session_state:
        st.session_state.flash_message = None


# ---------------------------------------------------------------------------
# Analytics Helper Functions
# ---------------------------------------------------------------------------
def compute_summary(expenses: list):
    """Compute total spend, transaction count, category totals, and counts."""
    total_amount = sum(item["Amount"] for item in expenses)
    total_transactions = len(expenses)
    category_totals = {}
    category_counts = {}

    for item in expenses:
        cat = item["Category"]
        category_totals[cat] = category_totals.get(cat, 0.0) + item["Amount"]
        category_counts[cat] = category_counts.get(cat, 0) + 1

    return total_amount, total_transactions, category_totals, category_counts


def build_pie_chart(category_totals: dict):
    """Create a dark-themed donut/pie chart of category expenses."""
    labels = list(category_totals.keys())
    values = list(category_totals.values())
    colors = [CATEGORY_META.get(cat, DEFAULT_CATEGORY_META)["color"] for cat in labels]
    total_val = sum(values)

    fig, ax = plt.subplots(figsize=(6.2, 4.6), dpi=140)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0b1120")

    wedges, _, autotexts = ax.pie(
        values,
        labels=None,
        autopct=lambda pct: f"{pct:.1f}%" if pct >= 4 else "",
        startangle=140,
        colors=colors,
        pctdistance=0.76,
        wedgeprops={"width": 0.44, "edgecolor": "#0b1120", "linewidth": 2.2},
        textprops={"color": "#ffffff", "fontsize": 9.5, "fontweight": "bold"},
    )

    for autotext in autotexts:
        autotext.set_color("#f8fafc")

    # Center donut label
    ax.text(
        0,
        0.06,
        "Total Spend",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#94a3b8",
        fontweight="normal",
    )
    ax.text(
        0,
        -0.12,
        f"₹{total_val:,.0f}",
        ha="center",
        va="center",
        fontsize=13,
        color="#f8fafc",
        fontweight="bold",
    )

    legend_labels = [
        f"{cat} (₹{val:,.0f})" for cat, val in zip(labels, values)
    ]
    legend = ax.legend(
        wedges,
        legend_labels,
        title="Categories",
        loc="center left",
        bbox_to_anchor=(0.95, 0.5),
        frameon=False,
        fontsize=9,
        title_fontsize=10,
    )
    legend.get_title().set_color("#c4b5fd")
    for text in legend.get_texts():
        text.set_color("#e2e8f0")

    ax.set_title(
        "Expense Distribution by Category",
        color="#f8fafc",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    fig.tight_layout()
    return fig


def build_bar_chart(category_totals: dict):
    """Create a dark-themed category-wise bar chart."""
    sorted_items = sorted(category_totals.items(), key=lambda x: x[1], reverse=True)
    labels = [item[0] for item in sorted_items]
    values = [item[1] for item in sorted_items]
    colors = [CATEGORY_META.get(cat, DEFAULT_CATEGORY_META)["color"] for cat in labels]

    fig, ax = plt.subplots(figsize=(6.2, 4.6), dpi=140)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0b1120")

    bars = ax.bar(labels, values, color=colors, width=0.55, edgecolor="#1e293b", linewidth=1)

    max_val = max(values) if values else 1
    ax.set_ylim(0, max_val * 1.18)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max_val * 0.025,
            f"₹{val:,.0f}",
            ha="center",
            va="bottom",
            color="#e2e8f0",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_title(
        "Category-wise Spending (₹)",
        color="#f8fafc",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Expense Categories", color="#94a3b8", fontsize=10, labelpad=8)
    ax.set_ylabel("Amount (₹)", color="#94a3b8", fontsize=10, labelpad=8)

    ax.tick_params(axis="x", colors="#e2e8f0", labelsize=9.5)
    ax.tick_params(axis="y", colors="#94a3b8", labelsize=9)
    plt.xticks(rotation=20, ha="right")

    ax.grid(axis="y", color="#334155", linestyle="--", linewidth=0.7, alpha=0.5)
    ax.set_axisbelow(True)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color("#334155")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Sidebar Renderer
# ---------------------------------------------------------------------------
def render_sidebar(model):
    with st.sidebar:
        st.markdown(
            """
<div style="padding: 0.5rem 0 1rem 0;">
<div style="font-size: 1.35rem; font-weight: 800; color: #f8fafc;">💎 Smart Expense AI</div>
<div style="font-size: 0.82rem; color: #a78bfa; margin-top: 0.2rem;">AIML Mini Project Dashboard</div>
</div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### 🤖 ML Model Overview")
        model_classes = list(getattr(model, "classes_", CATEGORY_META.keys()))
        st.markdown(
            f"""
<div class="glass-panel" style="padding: 0.9rem 1rem; font-size: 0.85rem;">
<div style="color: #cbd5e1; margin-bottom: 0.35rem;"><b>Model File:</b> <code>expense_model.pkl</code></div>
<div style="color: #cbd5e1; margin-bottom: 0.35rem;"><b>Pipeline:</b> CountVectorizer + MultinomialNB</div>
<div style="color: #cbd5e1;"><b>Categories:</b> {len(model_classes)} Trained Classes</div>
</div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### 🏷️ Supported Categories")
        for cat_name, meta in CATEGORY_META.items():
            st.markdown(
                f"""
<div class="sidebar-cat-item">
<span>{meta['icon']} <b>{cat_name}</b></span>
<span style="color: #94a3b8; font-size: 0.75rem;">{meta['desc'].split(',')[0]}</span>
</div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.caption("Tip: Enter everyday expense descriptions like `lunch`, `petrol`, `electricity bill`, `shoes`, `medicine`, or `movie ticket`.")


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
def main():
    inject_custom_css()
    init_session_state()

    try:
        model = load_ml_model()
    except FileNotFoundError:
        st.error("Trained model file `expense_model.pkl` was not found in the project directory.")
        st.stop()
    except Exception as exc:
        st.error(f"Unable to load `expense_model.pkl`: {exc}")
        st.stop()

    render_sidebar(model)

    # Show any post-rerun flash message cleanly
    if st.session_state.flash_message:
        msg_type, msg_text = st.session_state.flash_message
        if msg_type == "success":
            st.success(msg_text)
        elif msg_type == "info":
            st.info(msg_text)
        st.session_state.flash_message = None

    # Hero Welcome Banner
    active_user = st.session_state.get("user_name_input", "").strip()
    welcome_greeting = (
        f"Welcome back, {html.escape(active_user)}!"
        if active_user
        else "Welcome to Smart Expense Categorization!"
    )

    st.markdown(
        f"""
<div class="hero-banner">
<div class="hero-badge">⚡ AI/ML Personal Finance Intelligence</div>
<h1 class="hero-title">💎 Smart Expense Categorization</h1>
<p class="hero-subtitle">
<b>{welcome_greeting}</b> Track your daily spending in Indian Rupees (₹) and let the trained Machine Learning model automatically classify every expense into its category.
</p>
</div>
        """,
        unsafe_allow_html=True,
    )

    # Compute current metrics from session state
    expenses = st.session_state.expenses
    total_amount, total_transactions, category_totals, category_counts = compute_summary(expenses)
    active_categories = len(category_totals)
    avg_expense = (total_amount / total_transactions) if total_transactions > 0 else 0.0

    # -----------------------------------------------------------------------
    # 1. Dashboard KPI Cards
    # -----------------------------------------------------------------------
    st.markdown('<div class="section-header">📊 Dashboard Overview</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"""
<div class="kpi-card">
<div class="kpi-label">💰 Total Expenses</div>
<div class="kpi-value">₹{total_amount:,.2f}</div>
<div class="kpi-sub">Cumulative recorded spend</div>
</div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
<div class="kpi-card">
<div class="kpi-label">🧾 Total Transactions</div>
<div class="kpi-value">{total_transactions}</div>
<div class="kpi-sub">Logged in this session</div>
</div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            f"""
<div class="kpi-card">
<div class="kpi-label">🏷️ Expense Categories</div>
<div class="kpi-value">{active_categories} / {len(CATEGORY_META)}</div>
<div class="kpi-sub">Active out of 6 ML classes</div>
</div>
            """,
            unsafe_allow_html=True,
        )

    with col4:
        st.markdown(
            f"""
<div class="kpi-card">
<div class="kpi-label">📈 Average Spend</div>
<div class="kpi-value">₹{avg_expense:,.2f}</div>
<div class="kpi-sub">Per transaction average</div>
</div>
            """,
            unsafe_allow_html=True,
        )

    # -----------------------------------------------------------------------
    # 2. Add Expense & Live ML Prediction
    # -----------------------------------------------------------------------
    st.markdown('<div class="section-header">➕ Add New Expense</div>', unsafe_allow_html=True)

    form_col, result_col = st.columns([1.35, 1.0], gap="large")

    with form_col:
        name = st.text_input(
            "👤 User Name",
            key="user_name_input",
            placeholder="Enter your name (e.g., Rahul)",
        )
        expense = st.text_input(
            "📝 Expense Description",
            key="expense_desc_input",
            placeholder="e.g., lunch, petrol, electricity bill, medicine, movie ticket",
        )
        amount = st.number_input(
            "💵 Amount (₹)",
            min_value=0.0,
            step=10.0,
            format="%.2f",
            key="expense_amount_input",
        )

        add_clicked = st.button("✨ Add Expense & Predict Category", type="primary", width="stretch")

        if add_clicked:
            clean_name = name.strip()
            clean_expense = expense.strip().lower()

            if not clean_name:
                st.warning("⚠️ Please enter your name before adding an expense!")
            elif not clean_expense:
                st.warning("⚠️ Please enter an expense description (e.g., lunch, petrol, shoes)!")
            elif amount <= 0:
                st.warning("⚠️ Please enter a valid amount greater than ₹0.00!")
            else:
                predicted_category, confidence_pct = predict_expense_category(model, clean_expense)

                entry = {
                    "User": clean_name,
                    "Expense": clean_expense,
                    "Amount": float(amount),
                    "Category": predicted_category,
                    "Confidence (%)": round(confidence_pct, 1) if confidence_pct is not None else 0.0,
                    "Added At": datetime.now().strftime("%d %b %Y, %I:%M %p"),
                }
                st.session_state.expenses.append(entry)
                st.session_state.last_prediction = entry
                st.session_state.confirm_reset = False
                st.rerun()

    with result_col:
        last_pred = st.session_state.last_prediction
        if last_pred:
            cat = last_pred["Category"]
            meta = CATEGORY_META.get(cat, DEFAULT_CATEGORY_META)
            conf_text = f"{last_pred['Confidence (%)']:.1f}%"
            st.markdown(
                f"""
<div class="glass-panel">
<div style="color: #34d399; font-weight: 700; font-size: 0.9rem; margin-bottom: 0.6rem;">
✅ Expense Categorized & Saved
</div>
<div style="margin-bottom: 0.85rem;">
<span class="prediction-pill">{meta['icon']} {html.escape(cat)}</span>
</div>
<div style="color: #cbd5e1; font-size: 0.92rem; line-height: 1.75;">
<div><b>User:</b> {html.escape(last_pred['User'])}</div>
<div><b>Expense:</b> {html.escape(last_pred['Expense'].title())}</div>
<div><b>Amount:</b> ₹{last_pred['Amount']:,.2f}</div>
<div><b>ML Confidence:</b> {conf_text}</div>
</div>
</div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
<div class="glass-panel">
<div style="color: #c4b5fd; font-weight: 700; font-size: 0.98rem; margin-bottom: 0.5rem;">
🤖 Real-Time ML Prediction Ready
</div>
<p style="color: #94a3b8; font-size: 0.88rem; line-height: 1.6; margin: 0;">
Enter your name, an expense description, and the amount in ₹. Our pre-trained <b>Scikit-learn</b> model (<code>expense_model.pkl</code>) will automatically predict the right category among <b>Food</b>, <b>Travel</b>, <b>Shopping</b>, <b>Bills</b>, <b>Medical</b>, and <b>Entertainment</b>.
</p>
</div>
                """,
                unsafe_allow_html=True,
            )

    # -----------------------------------------------------------------------
    # 3. Category-wise Expense Summary (All 6 Categories)
    # -----------------------------------------------------------------------
    st.markdown('<div class="section-header">🏷️ Category-wise Expense Summary</div>', unsafe_allow_html=True)

    cat_names = list(CATEGORY_META.keys())
    for row_start in range(0, len(cat_names), 3):
        cols = st.columns(3)
        for idx, cat_name in enumerate(cat_names[row_start:row_start + 3]):
            meta = CATEGORY_META[cat_name]
            cat_sum = category_totals.get(cat_name, 0.0)
            cat_count = category_counts.get(cat_name, 0)
            share_pct = (cat_sum / total_amount * 100.0) if total_amount > 0 else 0.0
            tx_label = "transaction" if cat_count == 1 else "transactions"

            with cols[idx]:
                st.markdown(
                    f"""
<div class="cat-card">
<div class="cat-card-top">
<span class="cat-name">{meta['icon']} {cat_name}</span>
<span class="cat-amount">₹{cat_sum:,.2f}</span>
</div>
<div class="cat-meta">
<span>{cat_count} {tx_label}</span>
<span>{share_pct:.1f}% of total</span>
</div>
<div class="cat-bar-bg">
<div class="cat-bar-fill" style="width: {min(share_pct, 100):.1f}%; background: {meta['color']};"></div>
</div>
</div>
                    """,
                    unsafe_allow_html=True,
                )

    # -----------------------------------------------------------------------
    # 4. Tabs for Expense Analytics & Expense History
    # -----------------------------------------------------------------------
    st.markdown('<div class="section-header">📉 Analytics & Expense Management</div>', unsafe_allow_html=True)

    tab_analytics, tab_history = st.tabs(["📊 Expense Analytics", "🧾 Expense History & Actions"])

    with tab_analytics:
        if category_totals:
            chart_col1, chart_col2 = st.columns(2, gap="large")
            with chart_col1:
                pie_fig = build_pie_chart(category_totals)
                st.pyplot(pie_fig, width="stretch")
                plt.close(pie_fig)

            with chart_col2:
                bar_fig = build_bar_chart(category_totals)
                st.pyplot(bar_fig, width="stretch")
                plt.close(bar_fig)

            # Spending Insights Panel
            top_cat = max(category_totals, key=category_totals.get)
            top_cat_amount = category_totals[top_cat]
            top_cat_pct = (top_cat_amount / total_amount * 100.0) if total_amount > 0 else 0.0
            top_meta = CATEGORY_META.get(top_cat, DEFAULT_CATEGORY_META)
            highest_tx = max(expenses, key=lambda x: x["Amount"])

            st.markdown("#### 🔍 Category-wise Spending Analysis")
            insight_col1, insight_col2, insight_col3 = st.columns(3)
            with insight_col1:
                st.markdown(
                    f"""
<div class="glass-panel">
<div class="kpi-label">🏆 Top Spending Category</div>
<div style="font-size: 1.25rem; font-weight: 700; color: #f8fafc;">{top_meta['icon']} {top_cat}</div>
<div class="kpi-sub">₹{top_cat_amount:,.2f} ({top_cat_pct:.1f}% of total)</div>
</div>
                    """,
                    unsafe_allow_html=True,
                )
            with insight_col2:
                st.markdown(
                    f"""
<div class="glass-panel">
<div class="kpi-label">💸 Highest Single Expense</div>
<div style="font-size: 1.25rem; font-weight: 700; color: #f8fafc;">{html.escape(highest_tx['Expense'].title())}</div>
<div class="kpi-sub">₹{highest_tx['Amount']:,.2f} • {highest_tx['Category']}</div>
</div>
                    """,
                    unsafe_allow_html=True,
                )
            with insight_col3:
                st.markdown(
                    f"""
<div class="glass-panel">
<div class="kpi-label">🧮 Total Calculated Spend</div>
<div style="font-size: 1.25rem; font-weight: 700; color: #f8fafc;">₹{total_amount:,.2f}</div>
<div class="kpi-sub">Across {active_categories} active categories</div>
</div>
                    """,
                    unsafe_allow_html=True,
                )

            analysis_rows = [
                {
                    "Category": f"{CATEGORY_META.get(cat, DEFAULT_CATEGORY_META)['icon']} {cat}",
                    "Transactions": category_counts[cat],
                    "Total Spent (₹)": round(val, 2),
                    "Share (%)": round((val / total_amount) * 100.0, 1) if total_amount > 0 else 0.0,
                }
                for cat, val in sorted(category_totals.items(), key=lambda x: x[1], reverse=True)
            ]
            analysis_df = pd.DataFrame(analysis_rows)
            st.dataframe(
                analysis_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Total Spent (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                    "Share (%)": st.column_config.ProgressColumn(
                        min_value=0,
                        max_value=100,
                        format="%.1f%%",
                    ),
                },
            )
        else:
            st.markdown(
                """
<div class="glass-panel" style="text-align: center; padding: 2.2rem 1.5rem;">
<div style="font-size: 2rem; margin-bottom: 0.5rem;">📊</div>
<div style="font-size: 1.1rem; font-weight: 700; color: #f8fafc; margin-bottom: 0.35rem;">
No Analytics Available Yet
</div>
<div style="color: #94a3b8; font-size: 0.92rem;">
Add your first expense above to unlock the interactive pie chart, bar chart, and category-wise spending analysis.
</div>
</div>
                """,
                unsafe_allow_html=True,
            )

    with tab_history:
        if expenses:
            df_history = pd.DataFrame(expenses)
            df_display = df_history[["User", "Expense", "Amount", "Category", "Confidence (%)", "Added At"]].copy()
            df_display["Expense"] = df_display["Expense"].str.title()
            df_display.insert(0, "#", range(1, len(df_display) + 1))

            st.dataframe(
                df_display,
                width="stretch",
                hide_index=True,
                column_config={
                    "#": st.column_config.NumberColumn(width="small"),
                    "Amount": st.column_config.NumberColumn("Amount (₹)", format="₹%.2f"),
                    "Confidence (%)": st.column_config.NumberColumn("ML Confidence", format="%.1f%%"),
                },
            )

            st.markdown("#### ⚙️ Manage Recorded Expenses")
            action_col1, action_col2 = st.columns([1.4, 1.0], gap="large")

            with action_col1:
                expense_indices = list(range(len(expenses)))
                selected_idx = st.selectbox(
                    "Select an expense to delete",
                    expense_indices,
                    format_func=lambda i: (
                        f"#{i + 1} • {expenses[i]['Expense'].title()} — "
                        f"₹{expenses[i]['Amount']:,.2f} ({expenses[i]['Category']})"
                    ),
                )
                if st.button("🗑️ Delete Selected Expense", width="stretch"):
                    removed = st.session_state.expenses.pop(selected_idx)
                    st.session_state.confirm_reset = False
                    st.session_state.flash_message = (
                        "success",
                        f"Deleted '{removed['Expense'].title()}' (₹{removed['Amount']:,.2f}).",
                    )
                    st.rerun()

            with action_col2:
                csv_data = df_history.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Expenses CSV",
                    data=csv_data,
                    file_name="smart_expense_history.csv",
                    mime="text/csv",
                    width="stretch",
                )

                if not st.session_state.confirm_reset:
                    if st.button("🔄 Reset All Expense Data", width="stretch"):
                        st.session_state.confirm_reset = True
                        st.rerun()
                else:
                    st.warning(
                        f"Are you sure you want to delete all {len(expenses)} recorded expenses? "
                        "This action cannot be undone."
                    )
                    confirm_col, cancel_col = st.columns(2)
                    with confirm_col:
                        if st.button("✅ Confirm Reset", type="primary", width="stretch"):
                            st.session_state.expenses = []
                            st.session_state.last_prediction = None
                            st.session_state.confirm_reset = False
                            st.session_state.flash_message = (
                                "info",
                                "All expense records have been reset.",
                            )
                            st.rerun()
                    with cancel_col:
                        if st.button("❌ Cancel", width="stretch"):
                            st.session_state.confirm_reset = False
                            st.rerun()
        else:
            st.markdown(
                """
<div class="glass-panel" style="text-align: center; padding: 2.2rem 1.5rem;">
<div style="font-size: 2rem; margin-bottom: 0.5rem;">🧾</div>
<div style="font-size: 1.1rem; font-weight: 700; color: #f8fafc; margin-bottom: 0.35rem;">
No Expenses Recorded Yet
</div>
<div style="color: #94a3b8; font-size: 0.92rem;">
Use the <b>Add New Expense</b> section above to log expenses and view them in your history table.
</div>
</div>
                """,
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
