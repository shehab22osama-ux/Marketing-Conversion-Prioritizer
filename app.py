from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import shap
import matplotlib.pyplot as plt

# ============================================================
# Marketing Conversion Prioritizer | Elite Dashboard
# ============================================================

st.set_page_config(
    page_title="MCP | Marketing Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Visual design ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family: Manrope, sans-serif;}
.stApp {background:#080e1b;color:#eef4ff;}
[data-testid="stHeader"] {background:rgba(8,14,27,.94);}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#111d34,#0b1426);border-right:1px solid #23314b;}
.block-container {max-width:1500px;padding-top:1.6rem;padding-bottom:3rem;}
.hero {padding:30px 34px;border-radius:24px;margin-bottom:22px;
background:radial-gradient(circle at 82% 15%,rgba(20,184,166,.22),transparent 28%),
linear-gradient(115deg,#172744,#102038 60%,#12313a);border:1px solid #2a405b;}
.hero-kicker {font-size:.72rem;letter-spacing:.18em;text-transform:uppercase;color:#5eead4;font-weight:800;}
.hero h1 {font-size:2.45rem;line-height:1.15;color:#f8fbff;margin:.45rem 0 .55rem;font-weight:800;}
.hero p {color:#b6c7dd;margin:0;font-size:1rem;}
.section-kicker {color:#5eead4;font-size:.7rem;letter-spacing:.16em;text-transform:uppercase;font-weight:800;margin-top:10px;}
.section-title {font-size:1.45rem;font-weight:800;color:#f4f8ff;margin:.1rem 0 .8rem;}
.metric-card {background:linear-gradient(145deg,#15233b,#101a2d);border:1px solid #293a55;border-radius:17px;padding:17px 19px;min-height:108px;}
.metric-label {font-size:.72rem;color:#9db0ca;text-transform:uppercase;letter-spacing:.08em;font-weight:700;}
.metric-value {font-size:1.7rem;color:#f8fbff;font-weight:800;margin-top:5px;}
.metric-sub {font-size:.74rem;color:#8da2bf;margin-top:2px;}
.panel {background:#111c30;border:1px solid #263751;border-radius:18px;padding:18px 20px;}
div[data-testid="stForm"] {background:#101b30;border:1px solid #263751;border-radius:18px;padding:18px 20px;}
div[data-baseweb="input"]>div,div[data-baseweb="select"]>div {background:#0c1628;border-color:#2b3c56;border-radius:10px;}
.stButton>button, [data-testid="stFormSubmitButton"] button {background:linear-gradient(90deg,#0f9f91,#087e79);color:white;border:0;border-radius:11px;font-weight:800;min-height:44px;}
.stButton>button:hover,[data-testid="stFormSubmitButton"] button:hover {color:white;border:1px solid #5eead4;filter:brightness(1.1);}
div[data-testid="stMetric"] {background:#14213a;border:1px solid #2a3b57;padding:14px;border-radius:14px;}
hr {border-color:#25344d;}
.small-note {color:#91a5c0;font-size:.78rem;}
.footer {text-align:center;color:#71839f;font-size:.75rem;border-top:1px solid #24334a;padding-top:18px;margin-top:35px;}
</style>
""", unsafe_allow_html=True)

# ---------- Model and dataset loading ----------
APP_DIR = Path(__file__).resolve().parent
SEARCH_ROOTS = [APP_DIR, APP_DIR.parent, *list(APP_DIR.parents)[:4]]

# The trained pipeline is hosted on Hugging Face because it exceeds
# GitHub's browser upload limit. Keep this repository public.
HF_MODEL_URL = (
    "https://huggingface.co/shehab3145/marketing-conversion-prioritizer/"
    "resolve/main/best_model.pkl"
)

def locate_file(filename):
    # Search nearby folders recursively for optional local project files.
    checked = set()
    for base in SEARCH_ROOTS:
        if not base.exists():
            continue
        try:
            candidates = [base / filename]
            candidates += list(base.glob(f"*/{filename}"))
            candidates += list(base.glob(f"**/{filename}"))
            for path in candidates:
                try:
                    resolved = path.resolve()
                    if resolved in checked:
                        continue
                    checked.add(resolved)
                    if resolved.is_file():
                        return resolved
                except (OSError, RuntimeError):
                    pass
        except (OSError, PermissionError):
            pass
    return None

@st.cache_resource(show_spinner="Downloading trained model from Hugging Face...")
def get_model_path():
    # Cache the downloaded artifact on the Streamlit host.
    cache_dir = Path.home() / ".cache" / "marketing_conversion_prioritizer"
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_file = cache_dir / "best_model.pkl"

    if not model_file.exists() or model_file.stat().st_size == 0:
        import urllib.request
        temporary_file = cache_dir / "best_model.pkl.tmp"
        try:
            request = urllib.request.Request(
                HF_MODEL_URL,
                headers={"User-Agent": "Marketing-Conversion-Prioritizer/1.0"}
            )
            with urllib.request.urlopen(request, timeout=180) as response:
                with open(temporary_file, "wb") as output:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)
            temporary_file.replace(model_file)
        except Exception:
            if temporary_file.exists():
                temporary_file.unlink()
            raise

    return str(model_file)

DATA_PATH = locate_file("bank-full.csv")

FEATURES = [
    "age", "job", "marital", "education", "default", "balance",
    "housing", "loan", "contact", "day", "month", "campaign",
    "pdays", "previous", "poutcome",
]

@st.cache_resource
def load_pipeline(path):
    return joblib.load(path)

@st.cache_data
def load_bank_data(path):
    return pd.read_csv(path, sep=";")

try:
    MODEL_PATH = get_model_path()
    model = load_pipeline(MODEL_PATH)
except Exception as e:
    st.error(f"Could not download or load the trained model from Hugging Face: {e}")
    st.info("Check that the Hugging Face model repository is public and contains best_model.pkl.")
    st.stop()

dataset = None
if DATA_PATH is not None:
    try:
        dataset = load_bank_data(str(DATA_PATH))
    except Exception:
        dataset = None

FALLBACK = {
    "job":["admin.","blue-collar","entrepreneur","housemaid","management","retired","self-employed","services","student","technician","unemployed","unknown"],
    "marital":["divorced","married","single"],
    "education":["primary","secondary","tertiary","unknown"],
    "default":["no","yes"], "housing":["no","yes"], "loan":["no","yes"],
    "contact":["cellular","telephone","unknown"],
    "month":["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"],
    "poutcome":["failure","other","success","unknown"],
}
def choices(col):
    if dataset is not None and col in dataset:
        return sorted(dataset[col].dropna().astype(str).unique().tolist())
    return FALLBACK[col]

def find_class(label):
    classes = list(model.classes_)
    for v in (label, str(label)):
        if v in classes:
            return classes.index(v)
    raise ValueError(f"Target class {label} not found in {classes}")

try:
    IDX_NO = find_class(0) if 0 in list(model.classes_) else find_class("no")
    IDX_YES = find_class(1) if 1 in list(model.classes_) else find_class("yes")
except Exception as e:
    st.error(f"Unexpected model classes: {e}")
    st.stop()

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 🏦 MCP")
    st.caption("Marketing Conversion Prioritizer")
    st.divider()
    page = st.radio("Workspace", ["Executive overview", "Customer prediction", "Model & data"], label_visibility="visible")
    st.divider()
    st.markdown("**Model status**")
    st.success("Pipeline loaded")
    st.caption(f"Model: `{Path(MODEL_PATH).name}`")
    st.caption("Random Forest · Binary classification")
    st.divider()
    st.caption("Academic project | Decision-support prototype")

# ---------- Header ----------
st.markdown("""
<div class="hero">
  <div class="hero-kicker">Banking · Customer intelligence · Predictive analytics</div>
  <h1>Marketing Conversion Prioritizer</h1>
  <p>Prioritize customer outreach with machine-learning predictions and transparent, customer-level explanations.</p>
</div>
""", unsafe_allow_html=True)

# ---------- Executive overview ----------
if page == "Executive overview":
    st.markdown('<div class="section-kicker">Executive overview</div><div class="section-title">Campaign intelligence at a glance</div>', unsafe_allow_html=True)
    if dataset is not None and "y" in dataset.columns:
        total = len(dataset)
        yes = int((dataset["y"].astype(str).str.lower() == "yes").sum())
        no = total - yes
        rate = yes / total if total else 0
        c1,c2,c3,c4 = st.columns(4)
        for col, label, value, sub in [
            (c1,"Customers in dataset",f"{total:,}","Historical campaign records"),
            (c2,"Subscribed",f"{yes:,}","Target class: Yes"),
            (c3,"Not subscribed",f"{no:,}","Target class: No"),
            (c4,"Subscription rate",f"{rate:.1%}","Historical positive rate"),
        ]:
            col.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-sub">{sub}</div></div>',unsafe_allow_html=True)
        st.write("")
        left,right = st.columns([1.15,1])
        with left:
            st.markdown('<div class="panel">',unsafe_allow_html=True)
            st.markdown("**Target distribution**")
            counts = pd.DataFrame({"Customers":[no,yes]},index=["No subscription","Subscribed"])
            st.bar_chart(counts,horizontal=True,height=230)
            st.markdown('</div>',unsafe_allow_html=True)
        with right:
            st.markdown('<div class="panel">',unsafe_allow_html=True)
            st.markdown("**Dataset snapshot**")
            st.metric("Input columns",len([c for c in dataset.columns if c != "y"]))
            st.metric("Missing values",int(dataset.isna().sum().sum()))
            st.metric("Duplicate rows",int(dataset.duplicated().sum()))
            st.markdown('</div>',unsafe_allow_html=True)
        st.info("These are descriptive statistics from the historical dataset, not live bank performance.")
    else:
        st.warning("Dataset not found. Prediction remains available; place bank-full.csv beside the project files to enable dataset analytics.")
    st.markdown("#### What this application does")
    a,b,c = st.columns(3)
    a.markdown('<div class="metric-card"><div class="metric-label">01 · Predict</div><div class="metric-value">Customer outcome</div><div class="metric-sub">Estimate Yes / No using the saved pipeline.</div></div>',unsafe_allow_html=True)
    b.markdown('<div class="metric-card"><div class="metric-label">02 · Prioritize</div><div class="metric-value">Model scores</div><div class="metric-sub">Review relative model scores for both classes.</div></div>',unsafe_allow_html=True)
    c.markdown('<div class="metric-card"><div class="metric-label">03 · Explain</div><div class="metric-value">SHAP insights</div><div class="metric-sub">Understand feature contributions for one customer.</div></div>',unsafe_allow_html=True)

# ---------- Customer prediction ----------
elif page == "Customer prediction":
    st.markdown('<div class="section-kicker">Prediction workspace</div><div class="section-title">Build a customer profile</div>',unsafe_allow_html=True)
    st.caption("Complete the customer and campaign details, then run the trained model.")
    with st.form("customer_input", border=True):
        t1,t2,t3 = st.tabs(["👤 Customer profile","💳 Financial profile","📣 Campaign history"])
        with t1:
            x1,x2,x3 = st.columns(3)
            with x1:
                age = st.number_input("Age",18,100,35)
                job = st.selectbox("Job",choices("job"))
            with x2:
                marital = st.selectbox("Marital status",choices("marital"))
                education = st.selectbox("Education",choices("education"))
            with x3:
                default = st.selectbox("Credit in default?",choices("default"))
        with t2:
            x1,x2,x3 = st.columns(3)
            with x1:
                balance = st.number_input("Average yearly balance",value=1000,step=100)
            with x2:
                housing = st.selectbox("Housing loan?",choices("housing"))
            with x3:
                loan = st.selectbox("Personal loan?",choices("loan"))
        with t3:
            x1,x2,x3 = st.columns(3)
            with x1:
                contact = st.selectbox("Contact type",choices("contact"))
                day = st.number_input("Last contact day",1,31,15)
            with x2:
                month = st.selectbox("Last contact month",choices("month"))
                campaign = st.number_input("Contacts in current campaign",1,100,1)
            with x3:
                pdays = st.number_input("Days since previous contact (-1 = none)",-1,999, -1)
                previous = st.number_input("Previous contacts",0,100,0)
                poutcome = st.selectbox("Previous campaign outcome",choices("poutcome"))
        run = st.form_submit_button("⚡ Generate prediction",use_container_width=True)

    if run:
        customer = pd.DataFrame([{
            "age":int(age),"job":job,"marital":marital,"education":education,
            "default":default,"balance":int(balance),"housing":housing,"loan":loan,
            "contact":contact,"day":int(day),"month":month,"campaign":int(campaign),
            "pdays":int(pdays),"previous":int(previous),"poutcome":poutcome,
        }],columns=FEATURES)
        try:
            pred = model.predict(customer)[0]
            probs = model.predict_proba(customer)[0]
            p_no,p_yes = float(probs[IDX_NO]),float(probs[IDX_YES])
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()
        is_yes = pred == 1 or str(pred).lower() == "yes"
        st.divider()
        st.markdown('<div class="section-kicker">Prediction result</div><div class="section-title">Customer conversion assessment</div>',unsafe_allow_html=True)
        if is_yes:
            st.success("YES — The model predicts that the customer may subscribe.")
        else:
            st.warning("NO — The model predicts that the customer may not subscribe.")
        m1,m2,m3 = st.columns(3)
        m1.metric("Yes model score",f"{p_yes:.2%}")
        m2.metric("No model score",f"{p_no:.2%}")
        m3.metric("Predicted class","YES" if is_yes else "NO")
        st.markdown("**Relative model scores**")
        st.progress(min(max(p_yes,0.0),1.0),text=f"Yes score · {p_yes:.1%}")
        st.progress(min(max(p_no,0.0),1.0),text=f"No score · {p_no:.1%}")
        st.caption("Scores are produced by the classifier and are not guaranteed to be calibrated real-world probabilities.")
        with st.expander("Inspect customer input"):
            st.dataframe(customer,use_container_width=True,hide_index=True)

        st.divider()
        st.markdown('<div class="section-kicker">Explainable AI</div><div class="section-title">Why did the model make this prediction?</div>',unsafe_allow_html=True)
        try:
            prep = model.named_steps["preprocessor"]
            clf = model.named_steps["classifier"]
            transformed = prep.transform(customer)
            if hasattr(transformed,"toarray"):
                transformed = transformed.toarray()
            names = prep.get_feature_names_out()
            transformed_df = pd.DataFrame(transformed,columns=names)
            explainer = shap.TreeExplainer(clf)
            sv = explainer.shap_values(transformed_df)
            if isinstance(sv,np.ndarray) and sv.ndim == 3:
                local = sv[0,:,IDX_YES]
                base = np.asarray(explainer.expected_value).reshape(-1)[IDX_YES]
            elif isinstance(sv,list):
                local = sv[IDX_YES][0]
                base = np.asarray(explainer.expected_value).reshape(-1)[IDX_YES]
            else:
                local = np.asarray(sv)[0]
                base = np.asarray(explainer.expected_value).reshape(-1)[0]
            exp = shap.Explanation(values=np.asarray(local),base_values=float(base),
                data=transformed_df.iloc[0].values,feature_names=transformed_df.columns.tolist())
            fig = plt.figure(figsize=(10,6))
            shap.plots.waterfall(exp,max_display=12,show=False)
            st.pyplot(fig,use_container_width=True,clear_figure=True)
            plt.close(fig)
            st.caption("SHAP explains how features contribute to the model output; it does not prove causation.")
        except Exception as e:
            st.warning(f"Prediction succeeded, but SHAP explanation could not be displayed: {e}")

# ---------- Model and data ----------
else:
    st.markdown('<div class="section-kicker">Technical details</div><div class="section-title">Model & data transparency</div>',unsafe_allow_html=True)
    st.markdown("### Model architecture")
    st.write("The application loads the saved scikit-learn Pipeline, which includes preprocessing and the tuned Random Forest classifier. Raw customer inputs are passed to the full pipeline to preserve the training-time feature transformations.")
    st.code("Raw customer inputs → Preprocessing pipeline → Tuned Random Forest → Prediction + model scores → SHAP explanation",language="text")
    st.markdown("### Project evaluation")
    q1,q2,q3 = st.columns(3)
    q1.metric("Validation F1", "0.4692")
    q2.metric("Test F1", "0.4704")
    q3.metric("Test ROC-AUC", "0.8005")
    st.caption("These values are the previously recorded project evaluation results. They are not recomputed by this application.")
    st.markdown("### Responsible interpretation")
    st.markdown(
        "- The dataset is imbalanced, so accuracy alone is not sufficient.\n"
        "- Historical campaign patterns may not generalize to a different period or bank.\n"
        "- SHAP describes model behavior, not causal effects.\n"
        "- Model scores should not be interpreted as calibrated probabilities without a separate calibration assessment."
    )
    if dataset is not None:
        with st.expander("Dataset preview"):
            st.dataframe(dataset.head(20),use_container_width=True)

st.markdown('<div class="footer">MARKETING CONVERSION PRIORITIZER · MACHINE LEARNING PROJECT · EDUCATIONAL DECISION-SUPPORT PROTOTYPE</div>',unsafe_allow_html=True)
