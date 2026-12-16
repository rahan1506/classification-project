from datetime import date
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="HotelPredict AI | Hotel Booking Cancellation Prediction",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BG_IMAGE_B64 = "__BG_IMAGE_BASE64__"
MODEL_PATH = Path(__file__).resolve().parent / "hotel_cancellation_model.pkl"
MODEL_PATH = Path(__file__).resolve().parent / "hotel_cancellation_model.pkl"

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

if "booking_summary" not in st.session_state:
    st.session_state.booking_summary = {
        "Hotel": "City Hotel",
        "Lead Time": "45 d",
        "ADR": "105.00",
        "Deposit": "No Deposit",
        "Nights": 3,
        "Special Req.": 1,
    }


def get_season(month_name: str) -> str:
    season_map = {
        "December": "Winter",
        "January": "Winter",
        "February": "Winter",
        "March": "Spring",
        "April": "Spring",
        "May": "Spring",
        "June": "Summer",
        "July": "Summer",
        "August": "Summer",
        "September": "Autumn",
        "October": "Autumn",
        "November": "Autumn",
    }
    return season_map[month_name]


@st.cache_resource(show_spinner="Loading trained hotel cancellation model...")
def load_model():
    import sklearn.compose._column_transformer as ct
    from joblib.numpy_pickle import NumpyUnpickler
    from sklearn.tree._tree import Tree

    if not hasattr(ct, "_RemainderColsList"):
        class _RemainderColsList(list):
            pass

        ct._RemainderColsList = _RemainderColsList

    warnings.filterwarnings("ignore", category=UserWarning)

    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        new_node_dtype = np.dtype(
            {
                "names": [
                    "left_child",
                    "right_child",
                    "feature",
                    "threshold",
                    "left_cat_bitset",
                    "impurity",
                    "n_node_samples",
                    "weighted_n_node_samples",
                    "missing_go_to_left",
                    "split_kind",
                ],
                "formats": ["<i8", "<i8", "<i8", "<f8", ("<u4", (8,)), "<f8", "<i8", "<f8", "u1", "i1"],
                "offsets": [0, 8, 16, 24, 32, 64, 72, 80, 88, 89],
                "itemsize": 96,
                "aligned": True,
            }
        )

        class _TreeProxy:
            def __init__(self, n_features, n_classes, n_outputs):
                self._tree = Tree(n_features, n_classes, n_outputs, np.zeros(n_features, dtype=np.intp))

            def __setstate__(self, state):
                nodes = state["nodes"]
                if "left_cat_bitset" not in nodes.dtype.names:
                    new_nodes = np.zeros(len(nodes), dtype=new_node_dtype)
                    for name in nodes.dtype.names:
                        new_nodes[name] = nodes[name]
                    state = dict(state)
                    state["nodes"] = new_nodes
                self._tree.__setstate__(state)

        def _compat_tree(*args):
            if len(args) == 3:
                return _TreeProxy(*args)
            return Tree(*args)

        class _CompatUnpickler(NumpyUnpickler):
            def find_class(self, module, name):
                if module == "sklearn.tree._tree" and name == "Tree":
                    return _compat_tree
                return super().find_class(module, name)

        with open(MODEL_PATH, "rb") as f:
            model = _CompatUnpickler(str(MODEL_PATH), f, ensure_native_byte_order="auto").load()

        rf = model.named_steps.get("model")
        if rf is not None and hasattr(rf, "estimators_"):
            for est in rf.estimators_:
                if isinstance(getattr(est, "tree_", None), _TreeProxy):
                    est.tree_ = est.tree_._tree
                if not hasattr(est, "is_categorical_"):
                    est.is_categorical_ = None

        return model


def inject_styles() -> None:
    st.markdown(
        f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {{
    color-scheme: dark;
    --primary-color: #FFB323;
    --background-color: #080808;
    --secondary-background-color: #141414;
    --text-color: #FFFFFF;
}}

/* Hide default Streamlit chrome */
#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] {{
    display: none !important;
}}

/* Hide all scrollbars while keeping wheel/touch scrolling functional */
*,
html,
body,
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
section[data-testid="stMain"] {{
    scrollbar-width: none !important;
    -ms-overflow-style: none !important;
}}

*::-webkit-scrollbar,
html::-webkit-scrollbar,
body::-webkit-scrollbar,
[data-testid="stAppViewContainer"]::-webkit-scrollbar,
[data-testid="stMain"]::-webkit-scrollbar {{
    display: none !important;
    width: 0 !important;
    height: 0 !important;
}}

html, body, .stApp {{
    background-color: #080808 !important;
    color: #FFFFFF !important;
    font-family: 'Manrope', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    overflow-x: hidden;
}}

/* Completely STATIC Halftone Background */
[data-testid="stAppViewContainer"] {{
    background-color: #080808 !important;
    position: relative;
    overflow-x: hidden;
}}

[data-testid="stAppViewContainer"]::before {{
    content: "";
    position: fixed;
    inset: 0;
    z-index: 0;
    pointer-events: none;
    background-image:
        linear-gradient(180deg, rgba(8, 8, 8, 0.42) 0%, rgba(8, 8, 8, 0.58) 100%),
        url("data:image/jpeg;base64,{BG_IMAGE_B64}");
    background-size: cover;
    background-position: center center;
    background-repeat: no-repeat;
}}

[data-testid="stAppViewContainer"] > .main,
[data-testid="stMain"] {{
    position: relative;
    z-index: 2;
    background: transparent !important;
}}

.block-container,
[data-testid="stMainBlockContainer"] {{
    max-width: 1220px !important;
    padding: 1.4rem 2.2rem 2.8rem 2.2rem !important;
    margin: 0 auto !important;
    background: transparent !important;
}}

/* Top Navigation Bar */
.nav-brand {{
    display: flex;
    flex-direction: column;
    justify-content: center;
    line-height: 1.1;
    padding: 0.25rem 0;
}}

.nav-brand-title {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.25rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    color: #FFFFFF;
    text-transform: uppercase;
}}

.nav-brand-title span {{
    color: #FFB323;
}}

.nav-brand-sub {{
    font-size: 0.66rem;
    font-weight: 600;
    letter-spacing: 0.28em;
    color: #B8B8B8;
    text-transform: uppercase;
    margin-top: 0.22rem;
}}

.nav-divider {{
    height: 1px;
    width: 100%;
    background: #454545;
    opacity: 0.6;
    margin: 0.7rem 0 1.9rem 0;
}}

/* Navigation Buttons */
.st-key-nav_dashboard button,
.st-key-nav_model_details button,
.st-key-nav_contact button {{
    border-radius: 999px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.84rem !important;
    letter-spacing: 0.04em !important;
    padding: 0.45rem 0.9rem !important;
    min-height: 2.35rem !important;
    transition: background-color 0.2s ease, border-color 0.2s ease, color 0.2s ease !important;
}}

.st-key-nav_dashboard button[kind="primary"],
.st-key-nav_model_details button[kind="primary"],
.st-key-nav_contact button[kind="primary"],
.st-key-nav_dashboard button[data-testid="stBaseButton-primary"],
.st-key-nav_model_details button[data-testid="stBaseButton-primary"],
.st-key-nav_contact button[data-testid="stBaseButton-primary"] {{
    background-color: #FFB323 !important;
    color: #080808 !important;
    border: 1px solid #FFB323 !important;
    font-weight: 700 !important;
}}

.st-key-nav_dashboard button[kind="primary"] p,
.st-key-nav_model_details button[kind="primary"] p,
.st-key-nav_contact button[kind="primary"] p,
.st-key-nav_dashboard button[data-testid="stBaseButton-primary"] p,
.st-key-nav_model_details button[data-testid="stBaseButton-primary"] p,
.st-key-nav_contact button[data-testid="stBaseButton-primary"] p {{
    color: #080808 !important;
    font-weight: 700 !important;
}}

.st-key-nav_dashboard button[kind="secondary"],
.st-key-nav_model_details button[kind="secondary"],
.st-key-nav_contact button[kind="secondary"],
.st-key-nav_dashboard button[data-testid="stBaseButton-secondary"],
.st-key-nav_model_details button[data-testid="stBaseButton-secondary"],
.st-key-nav_contact button[data-testid="stBaseButton-secondary"] {{
    background-color: rgba(20, 20, 20, 0.84) !important;
    color: #B8B8B8 !important;
    border: 1px solid #454545 !important;
    font-weight: 600 !important;
}}

.st-key-nav_dashboard button[kind="secondary"]:hover,
.st-key-nav_model_details button[kind="secondary"]:hover,
.st-key-nav_contact button[kind="secondary"]:hover,
.st-key-nav_dashboard button[data-testid="stBaseButton-secondary"]:hover,
.st-key-nav_model_details button[data-testid="stBaseButton-secondary"]:hover,
.st-key-nav_contact button[data-testid="stBaseButton-secondary"]:hover {{
    color: #FFFFFF !important;
    border-color: #FFB323 !important;
    background-color: #171717 !important;
}}

/* Hero Section */
.hero-wrap {{
    padding: 0.6rem 1.2rem 0.6rem 0;
}}

.hero-kicker {{
    display: inline-flex;
    align-items: center;
    gap: 0.55rem;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: #FFD166;
    margin-bottom: 1.1rem;
}}

.hero-kicker-bar {{
    width: 24px;
    height: 2px;
    background-color: #FFB323;
    display: inline-block;
}}

.hero-headline {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(2.45rem, 4.2vw, 3.95rem);
    font-weight: 700;
    line-height: 1.03;
    letter-spacing: -0.025em;
    text-transform: uppercase;
    color: #FFFFFF;
    margin: 0 0 1.3rem 0;
}}

.hero-headline .accent {{
    color: #FFB323;
}}

.hero-desc {{
    font-size: 1.02rem;
    line-height: 1.6;
    color: #B8B8B8;
    max-width: 450px;
    margin: 0 0 1.9rem 0;
}}

.hero-features {{
    display: flex;
    flex-direction: column;
    gap: 0.85rem;
}}

.hero-feature-item {{
    display: flex;
    align-items: center;
    gap: 0.85rem;
    font-size: 0.95rem;
    font-weight: 600;
    color: #FFFFFF;
    letter-spacing: 0.02em;
}}

.hero-feature-icon {{
    width: 30px;
    height: 30px;
    border-radius: 8px;
    background: #141414;
    border: 1px solid #454545;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: #FFB323;
    font-size: 0.9rem;
    flex-shrink: 0;
}}

/* Right Panel – Dark Glassmorphism Form Card */
.st-key-form_panel {{
    background: rgba(23, 23, 23, 0.88) !important;
    backdrop-filter: blur(18px) !important;
    -webkit-backdrop-filter: blur(18px) !important;
    border: 1px solid #454545 !important;
    border-radius: 18px !important;
    padding: 1.55rem 1.7rem 1.75rem 1.7rem !important;
    box-shadow: 0 22px 50px rgba(0, 0, 0, 0.55) !important;
}}

.form-panel-header {{
    margin-bottom: 1rem;
}}

.form-panel-title {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.5rem;
    font-weight: 700;
    color: #FFFFFF;
    margin: 0 0 0.3rem 0;
    letter-spacing: -0.01em;
}}

.form-panel-desc {{
    font-size: 0.88rem;
    color: #B8B8B8;
    margin: 0;
    line-height: 1.5;
}}

/* Input Labels & Fields */
label[data-testid="stWidgetLabel"] p {{
    font-size: 0.74rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.06em !important;
    color: #B8B8B8 !important;
    text-transform: uppercase;
}}

div[data-baseweb="select"] > div,
div[data-baseweb="select"] > div > div,
div[data-baseweb="input"],
div[data-baseweb="input"] > div,
div[data-baseweb="base-input"],
.stNumberInput div[data-baseweb="input"] > div,
.stDateInput > div > div,
.stDateInput div[data-baseweb="input"] > div {{
    background-color: #1A1A1A !important;
    color: #FFFFFF !important;
    font-family: 'Manrope', sans-serif !important;
}}

div[data-baseweb="select"] > div,
div[data-baseweb="input"],
.stDateInput > div > div {{
    border: 1px solid #454545 !important;
    border-radius: 10px !important;
}}

div[data-baseweb="select"] > div > div {{
    border: none !important;
}}

div[data-baseweb="select"] span,
div[data-baseweb="select"] div,
div[data-baseweb="select"] input,
.stNumberInput input,
.stDateInput input {{
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    caret-color: #FFB323 !important;
    background-color: transparent !important;
}}

.stNumberInput input,
.stDateInput input {{
    background-color: #1A1A1A !important;
}}

div[data-baseweb="select"] > div:focus-within,
div[data-baseweb="input"]:focus-within,
div[data-baseweb="base-input"]:focus-within {{
    border-color: #FFB323 !important;
    box-shadow: 0 0 0 1px #FFB323 !important;
}}

div[data-baseweb="select"] svg,
.stDateInput svg {{
    fill: #FFB323 !important;
    color: #FFB323 !important;
}}

/* Dropdown & Calendar Popover */
div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
ul[data-testid="stSelectboxVirtualDropdown"],
div[data-baseweb="calendar"],
div[data-baseweb="calendar"] > div {{
    background-color: #141414 !important;
    border: 1px solid #454545 !important;
    color: #FFFFFF !important;
}}

div[data-baseweb="calendar"] button,
div[data-baseweb="calendar"] div {{
    color: #FFFFFF !important;
}}

li[role="option"] {{
    background-color: #141414 !important;
    color: #FFFFFF !important;
}}

li[role="option"]:hover,
li[role="option"][aria-selected="true"] {{
    background-color: #242424 !important;
    color: #FFB323 !important;
}}

.stNumberInput button {{
    background-color: #171717 !important;
    border-color: #454545 !important;
    color: #FFFFFF !important;
}}

.stNumberInput button:hover {{
    color: #FFB323 !important;
    background-color: #222222 !important;
}}

/* Expander */
div[data-testid="stExpander"] {{
    background-color: #141414 !important;
    border: 1px solid #454545 !important;
    border-radius: 10px !important;
    margin-top: 0.35rem;
}}

div[data-testid="stExpander"] summary {{
    color: #FFD166 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
}}

div[data-testid="stCheckbox"] input {{
    accent-color: #FFB323 !important;
}}

/* Primary Predict Button */
.st-key-predict_cost_btn button {{
    width: 100% !important;
    background-color: #FFB323 !important;
    color: #080808 !important;
    border: 1px solid #FFB323 !important;
    border-radius: 12px !important;
    padding: 0.85rem 1.4rem !important;
    min-height: 3rem !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.95rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45) !important;
    transition: background-color 0.2s ease, border-color 0.2s ease !important;
}}

.st-key-predict_cost_btn button p {{
    color: #080808 !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em !important;
}}

.st-key-predict_cost_btn button:hover {{
    background-color: #FFC857 !important;
    border-color: #FFC857 !important;
    color: #080808 !important;
}}

/* Result Section */
.result-panel {{
    margin-top: 1.85rem;
    background: rgba(23, 23, 23, 0.9);
    border: 1px solid #454545;
    border-radius: 18px;
    padding: 1.65rem 2rem;
    display: grid;
    grid-template-columns: 1.05fr 1.6fr;
    gap: 2rem;
    align-items: center;
}}

.result-left {{
    border-right: 1px solid #454545;
    padding-right: 2rem;
}}

.result-label {{
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #B8B8B8;
    margin-bottom: 0.45rem;
}}

.result-outcome {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    color: #FFB323;
    line-height: 1.15;
    margin-bottom: 0.35rem;
    text-transform: uppercase;
}}

.result-outcome.honored {{
    color: #FFFFFF;
}}

.result-sub {{
    font-size: 0.86rem;
    color: #B8B8B8;
    margin: 0 0 0.75rem 0;
}}

.prob-bar-track {{
    width: 100%;
    height: 7px;
    background: #080808;
    border: 1px solid #454545;
    border-radius: 999px;
    overflow: hidden;
}}

.prob-bar-fill {{
    height: 100%;
    background: #FFB323;
    border-radius: 999px;
}}

.summary-grid {{
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 0.75rem;
}}

.summary-item {{
    padding: 0 0.75rem;
    border-right: 1px solid #454545;
}}

.summary-item:last-child {{
    border-right: none;
}}

.summary-key {{
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #B8B8B8;
    margin-bottom: 0.35rem;
}}

.summary-val {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.02rem;
    font-weight: 700;
    color: #FFFFFF;
}}

/* Editorial Pages (Model Details & Contact) */
.editorial-header {{
    margin-bottom: 2.1rem;
}}

.editorial-title {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(2.2rem, 4vw, 3.5rem);
    font-weight: 700;
    line-height: 1.05;
    letter-spacing: -0.02em;
    text-transform: uppercase;
    color: #FFFFFF;
    margin: 0;
}}

.editorial-title .accent {{
    color: #FFB323;
}}

.editorial-card {{
    background: rgba(23, 23, 23, 0.9);
    border: 1px solid #454545;
    border-radius: 16px;
    padding: 1.75rem 1.9rem;
    margin-bottom: 1.5rem;
}}

.editorial-section-label {{
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #FFB323;
    margin-bottom: 0.85rem;
}}

.editorial-text {{
    font-size: 0.96rem;
    line-height: 1.7;
    color: #B8B8B8;
    margin: 0;
}}

.metrics-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem;
    margin-top: 1.2rem;
}}

.metric-box {{
    background: #141414;
    border: 1px solid #454545;
    border-radius: 12px;
    padding: 0.9rem 1rem;
}}

.metric-name {{
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #B8B8B8;
}}

.metric-num {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.4rem;
    font-weight: 700;
    color: #FFB323;
    margin-top: 0.25rem;
}}

.pipeline-flow {{
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 0.45rem;
}}

.pipeline-step {{
    width: 100%;
    padding: 0.72rem 1.1rem;
    background: #141414;
    border: 1px solid #454545;
    border-radius: 10px;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.95rem;
    font-weight: 600;
    color: #FFFFFF;
}}

.pipeline-step.final {{
    border-color: #FFB323;
    color: #FFB323;
}}

.pipeline-arrow {{
    padding-left: 1rem;
    color: #FFB323;
    font-weight: 700;
    font-size: 1rem;
}}

.tech-grid {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.7rem;
}}

.tech-pill {{
    padding: 0.5rem 1rem;
    background: #141414;
    border: 1px solid #454545;
    border-radius: 999px;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.88rem;
    font-weight: 600;
    color: #FFFFFF;
}}

.contact-grid {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 1.2rem;
}}

.contact-item {{
    background: #141414;
    border: 1px solid #454545;
    border-radius: 14px;
    padding: 1.25rem 1.4rem;
}}

.contact-label {{
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: #FFB323;
    margin-bottom: 0.4rem;
}}

.contact-value {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.08rem;
    font-weight: 600;
    color: #FFFFFF;
    word-break: break-word;
}}

/* Responsive Breakpoints */
@media (max-width: 960px) {{
    .block-container,
    [data-testid="stMainBlockContainer"] {{
        padding: 1.2rem 1.2rem 2.2rem 1.2rem !important;
    }}
    .result-panel {{
        grid-template-columns: 1fr;
        gap: 1.4rem;
        padding: 1.4rem;
    }}
    .result-left {{
        border-right: none;
        border-bottom: 1px solid #454545;
        padding-right: 0;
        padding-bottom: 1.2rem;
    }}
    .summary-grid {{
        grid-template-columns: repeat(3, 1fr);
        gap: 1rem;
    }}
    .summary-item {{
        border-right: none;
        padding: 0;
    }}
    .metrics-row,
    .contact-grid {{
        grid-template-columns: 1fr 1fr;
    }}
}}

@media (max-width: 640px) {{
    .hero-headline {{
        font-size: 2.25rem;
    }}
    .summary-grid,
    .metrics-row,
    .contact-grid {{
        grid-template-columns: 1fr;
    }}
}}
</style>""",
        unsafe_allow_html=True,
    )


def render_navbar() -> None:
    left_col, right_col = st.columns([1.35, 1.25], vertical_alignment="center")
    with left_col:
        st.markdown(
            """<div class="nav-brand">
<div class="nav-brand-title">HOTELPREDICT <span>AI</span></div>
<div class="nav-brand-sub">MACHINE LEARNING</div>
</div>""",
            unsafe_allow_html=True,
        )

    with right_col:
        nav_items = [
            ("Dashboard", "nav_dashboard", "◈  Dashboard"),
            ("Model Details", "nav_model_details", "◇  Model Details"),
            ("Contact", "nav_contact", "◎  Contact"),
        ]
        n1, n2, n3 = st.columns(3, gap="small")
        for col, (page_key, widget_key, label) in zip([n1, n2, n3], nav_items):
            with col:
                btn_type = "primary" if st.session_state.page == page_key else "secondary"
                if st.button(label, key=widget_key, type=btn_type, width="stretch"):
                    st.session_state.page = page_key
                    st.rerun()

    st.markdown('<div class="nav-divider"></div>', unsafe_allow_html=True)


def render_dashboard(model) -> None:
    left_col, right_col = st.columns([1.05, 1.05], gap="large", vertical_alignment="center")

    with left_col:
        st.markdown(
            """<div class="hero-wrap">
<div class="hero-kicker">
<span class="hero-kicker-bar"></span>
INTELLIGENCE BEHIND EVERY BOOKING
</div>
<h1 class="hero-headline">
HOTEL<br>
BOOKING<br>
CANCELLATION<br>
<span class="accent">PREDICTION.</span>
</h1>
<p class="hero-desc">
Intelligent predictions for smarter hospitality demand and cancellation forecasting.
</p>
<div class="hero-features">
<div class="hero-feature-item">
<span class="hero-feature-icon">⚡</span>
<span>Fast Estimation.</span>
</div>
<div class="hero-feature-item">
<span class="hero-feature-icon">◆</span>
<span>ML Powered.</span>
</div>
<div class="hero-feature-item">
<span class="hero-feature-icon">✓</span>
<span>Reliable &amp; Simple.</span>
</div>
</div>
</div>""",
            unsafe_allow_html=True,
        )

    with right_col:
        with st.container(key="form_panel", border=True):
            st.markdown(
                """<div class="form-panel-header">
<h2 class="form-panel-title">Predict Cancellation Risk.</h2>
<p class="form-panel-desc">Enter reservation details to predict whether the booking will be honored or canceled.</p>
</div>""",
                unsafe_allow_html=True,
            )

            f1, f2 = st.columns(2, gap="medium")
            with f1:
                hotel = st.selectbox("Hotel Type", ["City Hotel", "Resort Hotel"])
                arrival_date = st.date_input("Arrival Date", value=date(2026, 7, 15))
                stays_in_weekend_nights = st.number_input("Weekend Nights", min_value=0, max_value=30, value=1, step=1)
                adults = st.number_input("Adults", min_value=1, max_value=20, value=2, step=1)
                market_segment = st.selectbox(
                    "Market Segment",
                    ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate", "Complementary", "Aviation", "Undefined"],
                )
                deposit_type = st.selectbox("Deposit Type", ["No Deposit", "Non Refund", "Refundable"])
                adr = st.number_input("Average Daily Rate (ADR)", min_value=0.0, max_value=5000.0, value=105.0, step=5.0, format="%.2f")
                previous_cancellations = st.number_input("Prev. Cancellations", min_value=0, max_value=50, value=0, step=1)

            with f2:
                lead_time = st.number_input("Lead Time (Days)", min_value=0, max_value=800, value=45, step=1)
                meal = st.selectbox("Meal Plan", ["BB", "HB", "FB", "SC", "Undefined"])
                stays_in_week_nights = st.number_input("Week Nights", min_value=0, max_value=60, value=2, step=1)
                children = st.number_input("Children", min_value=0, max_value=10, value=0, step=1)
                distribution_channel = st.selectbox(
                    "Distribution Channel",
                    ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"],
                )
                customer_type = st.selectbox("Customer Type", ["Transient", "Transient-Party", "Contract", "Group"])
                total_of_special_requests = st.number_input("Special Requests", min_value=0, max_value=10, value=1, step=1)
                country = st.selectbox(
                    "Country",
                    ["PRT", "GBR", "FRA", "ESP", "DEU", "ITA", "IRL", "BEL", "BRA", "NLD", "USA", "CHE", "CN", "AUT", "SWE", "CHN", "POL", "ISR", "RUS", "NOR", "ROU", "FIN", "DNK", "AUS", "AGO", "Unknown"],
                )

            with st.expander("Additional Room & History Parameters (Optional)", expanded=False):
                e1, e2 = st.columns(2, gap="medium")
                with e1:
                    babies = st.number_input("Babies", min_value=0, max_value=10, value=0, step=1)
                    reserved_room_type = st.selectbox("Reserved Room", ["A", "B", "C", "D", "E", "F", "G", "H", "L", "P"])
                    booking_changes = st.number_input("Booking Changes", min_value=0, max_value=30, value=0, step=1)
                    days_in_waiting_list = st.number_input("Days in Waiting List", min_value=0, max_value=400, value=0, step=1)
                    is_repeated_guest = 1 if st.checkbox("Repeated Guest", value=False) else 0
                with e2:
                    required_car_parking_spaces = st.number_input("Parking Spaces", min_value=0, max_value=10, value=0, step=1)
                    assigned_room_type = st.selectbox("Assigned Room", ["A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "L", "P"])
                    previous_bookings_not_canceled = st.number_input("Prev. Not Canceled", min_value=0, max_value=100, value=0, step=1)
                    agent = st.selectbox(
                        "Agent ID",
                        ["9.0", "Unknown", "240.0", "1.0", "14.0", "7.0", "6.0", "250.0", "241.0", "28.0", "8.0", "3.0", "37.0", "19.0", "40.0"],
                    )
                    has_company = 1 if st.checkbox("Corporate / Company", value=False) else 0

            st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)
            submitted = st.button("PREDICT CANCELLATION →", key="predict_cost_btn", type="primary", width="stretch")

            if submitted:
                arrival_month = arrival_date.strftime("%B")
                arrival_day_name = arrival_date.strftime("%A")
                arrival_week = int(arrival_date.isocalendar()[1])
                total_guests = int(adults + children + babies)
                total_nights = int(stays_in_weekend_nights + stays_in_week_nights)
                total_prev = int(previous_cancellations + previous_bookings_not_canceled)

                input_df = pd.DataFrame(
                    [
                        {
                            "hotel": hotel,
                            "lead_time": int(lead_time),
                            "arrival_date_year": int(arrival_date.year),
                            "arrival_date_month": arrival_month,
                            "arrival_date_week_number": arrival_week,
                            "arrival_date_day_of_month": int(arrival_date.day),
                            "stays_in_weekend_nights": int(stays_in_weekend_nights),
                            "stays_in_week_nights": int(stays_in_week_nights),
                            "adults": int(adults),
                            "children": int(children),
                            "babies": int(babies),
                            "meal": meal,
                            "country": country,
                            "market_segment": market_segment,
                            "distribution_channel": distribution_channel,
                            "is_repeated_guest": int(is_repeated_guest),
                            "previous_cancellations": int(previous_cancellations),
                            "previous_bookings_not_canceled": int(previous_bookings_not_canceled),
                            "reserved_room_type": reserved_room_type,
                            "assigned_room_type": assigned_room_type,
                            "booking_changes": float(booking_changes),
                            "deposit_type": deposit_type,
                            "agent": str(agent),
                            "days_in_waiting_list": float(days_in_waiting_list),
                            "customer_type": customer_type,
                            "adr": float(adr),
                            "required_car_parking_spaces": float(required_car_parking_spaces),
                            "total_of_special_requests": float(total_of_special_requests),
                            "arrival_day_name": arrival_day_name,
                            "has_agent": 0 if agent == "Unknown" else 1,
                            "has_company": int(has_company),
                            "total_guests": total_guests,
                            "total_nights": total_nights,
                            "is_family": 1 if (children + babies) > 0 else 0,
                            "is_long_stay": 1 if total_nights >= 7 else 0,
                            "total_previous_bookings": total_prev,
                            "has_previous_booking": 1 if total_prev > 0 else 0,
                            "previous_cancellation_rate": float(previous_cancellations / total_prev) if total_prev > 0 else 0.0,
                            "arrival_season": get_season(arrival_month),
                        }
                    ]
                )

                pred = int(model.predict(input_df)[0])
                cancel_prob = float(model.predict_proba(input_df)[0][1]) * 100.0 if hasattr(model, "predict_proba") else (100.0 if pred == 1 else 0.0)

                st.session_state.prediction_result = {
                    "pred": pred,
                    "cancel_prob": cancel_prob,
                }
                st.session_state.booking_summary = {
                    "Hotel": hotel.replace(" Hotel", ""),
                    "Lead Time": f"{int(lead_time)} d",
                    "ADR": f"{float(adr):.2f}",
                    "Deposit": deposit_type,
                    "Nights": total_nights,
                    "Special Req.": int(total_of_special_requests),
                }

    res = st.session_state.prediction_result
    s = st.session_state.booking_summary

    if res is None:
        outcome_html = '<div class="result-outcome">—</div>'
        sub_html = '<p class="result-sub">Select booking parameters and click Predict Cancellation.</p>'
        bar_width = 0.0
    elif res["pred"] == 1:
        outcome_html = f'<div class="result-outcome">LIKELY TO CANCEL · {res["cancel_prob"]:.1f}%</div>'
        sub_html = '<p class="result-sub">High cancellation risk predicted by the trained Random Forest pipeline.</p>'
        bar_width = min(max(res["cancel_prob"], 3.0), 100.0)
    else:
        retain_prob = 100.0 - res["cancel_prob"]
        outcome_html = f'<div class="result-outcome honored">LIKELY TO HONOR · {retain_prob:.1f}%</div>'
        sub_html = f'<p class="result-sub">Low cancellation risk ({res["cancel_prob"]:.1f}% cancel probability).</p>'
        bar_width = min(max(retain_prob, 3.0), 100.0)

    st.markdown(
        f"""<div class="result-panel">
<div class="result-left">
<div class="result-label">PREDICTION OUTCOME</div>
{outcome_html}
{sub_html}
<div class="prob-bar-track">
<div class="prob-bar-fill" style="width: {bar_width:.1f}%;"></div>
</div>
</div>
<div>
<div class="result-label" style="margin-bottom: 0.9rem;">BOOKING SUMMARY</div>
<div class="summary-grid">
<div class="summary-item">
<div class="summary-key">HOTEL</div>
<div class="summary-val">{s["Hotel"]}</div>
</div>
<div class="summary-item">
<div class="summary-key">LEAD TIME</div>
<div class="summary-val">{s["Lead Time"]}</div>
</div>
<div class="summary-item">
<div class="summary-key">ADR</div>
<div class="summary-val">{s["ADR"]}</div>
</div>
<div class="summary-item">
<div class="summary-key">DEPOSIT</div>
<div class="summary-val">{s["Deposit"]}</div>
</div>
<div class="summary-item">
<div class="summary-key">NIGHTS</div>
<div class="summary-val">{s["Nights"]}</div>
</div>
<div class="summary-item">
<div class="summary-key">SPECIAL REQ.</div>
<div class="summary-val">{s["Special Req."]}</div>
</div>
</div>
</div>
</div>""",
        unsafe_allow_html=True,
    )


def render_model_details() -> None:
    st.markdown(
        """<div class="editorial-header">
<div class="hero-kicker">
<span class="hero-kicker-bar"></span>
MODEL ARCHITECTURE
</div>
<h1 class="editorial-title">
THE INTELLIGENCE<br>
<span class="accent">BEHIND THE PREDICTION.</span>
</h1>
</div>""",
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.2, 1.0], gap="large")
    with col_left:
        st.markdown(
            """<div class="editorial-card">
<div class="editorial-section-label">ABOUT THE MODEL</div>
<p class="editorial-text">
HotelPredict AI runs the trained <strong>Random Forest Classifier</strong> pipeline saved in
<code>hotel_cancellation_model.pkl</code>. Trained on cleaned hotel reservation records from
<code>hotel_bookings.csv</code> across 39 engineered and raw features (stay duration, lead time,
guest composition, previous cancellation rate, deposit type, market segment, and arrival season),
it combines <code>StandardScaler</code> for continuous attributes and <code>OneHotEncoder</code>
for categorical attributes inside a unified scikit-learn <code>ColumnTransformer</code>.
</p>
<div class="metrics-row">
<div class="metric-box">
<div class="metric-name">ACCURACY</div>
<div class="metric-num">88.62%</div>
</div>
<div class="metric-box">
<div class="metric-name">F1 SCORE</div>
<div class="metric-num">0.7397</div>
</div>
<div class="metric-box">
<div class="metric-name">ROC-AUC</div>
<div class="metric-num">0.9370</div>
</div>
<div class="metric-box">
<div class="metric-name">PRECISION</div>
<div class="metric-num">79.35%</div>
</div>
</div>
</div>
<div class="editorial-card">
<div class="editorial-section-label">TECHNOLOGY STACK</div>
<div class="tech-grid">
<span class="tech-pill">Python</span>
<span class="tech-pill">Pandas</span>
<span class="tech-pill">NumPy</span>
<span class="tech-pill">Scikit-learn</span>
<span class="tech-pill">Joblib</span>
<span class="tech-pill">Streamlit</span>
</div>
</div>""",
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown(
            """<div class="editorial-card">
<div class="editorial-section-label">HOW IT WORKS</div>
<div class="pipeline-flow">
<div class="pipeline-step">Reservation Input</div>
<div class="pipeline-arrow">↓</div>
<div class="pipeline-step">Feature Engineering (Nights, Guests, Season, Rates)</div>
<div class="pipeline-arrow">↓</div>
<div class="pipeline-step">ColumnTransformer (Scaler + OneHotEncoder)</div>
<div class="pipeline-arrow">↓</div>
<div class="pipeline-step">Random Forest Classifier (200 Trees)</div>
<div class="pipeline-arrow">↓</div>
<div class="pipeline-step final">Cancellation Risk Prediction</div>
</div>
</div>""",
            unsafe_allow_html=True,
        )


def render_contact() -> None:
    st.markdown(
        """<div class="editorial-header">
<div class="hero-kicker">
<span class="hero-kicker-bar"></span>
DEVELOPER PROFILE
</div>
<h1 class="editorial-title">
LET'S <span class="accent">CONNECT.</span>
</h1>
</div>
<div class="editorial-card">
<div class="contact-grid">
<div class="contact-item">
<div class="contact-label">DEVELOPER</div>
<div class="contact-value">Your Name</div>
</div>
<div class="contact-item">
<div class="contact-label">ROLE</div>
<div class="contact-value">AI &amp; Data Science Student</div>
</div>
<div class="contact-item">
<div class="contact-label">GITHUB PROFILE</div>
<div class="contact-value">github.com/your-username</div>
</div>
<div class="contact-item">
<div class="contact-label">LINKEDIN PROFILE</div>
<div class="contact-value">linkedin.com/in/your-profile</div>
</div>
<div class="contact-item" style="grid-column: 1 / -1;">
<div class="contact-label">EMAIL ADDRESS</div>
<div class="contact-value">your.email@example.com</div>
</div>
</div>
</div>""",
        unsafe_allow_html=True,
    )


inject_styles()
render_navbar()

if st.session_state.page == "Dashboard":
    try:
        trained_model = load_model()
    except Exception as exc:
        st.error(f"Unable to load `{MODEL_PATH.name}`: {exc}")
        st.stop()
    render_dashboard(trained_model)
elif st.session_state.page == "Model Details":
    render_model_details()
else:
    render_contact()
