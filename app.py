import json

import pandas as pd
import streamlit as st

from predictor import predict_url
from train_models import GRAPHS, MODELS, REPORTS, ensure_dataset, train_models

st.set_page_config(page_title="Phishing URL Detector", page_icon="🛡️", layout="wide")
st.title("🛡️ Phishing URL Detector")

page = st.sidebar.radio(
    "Menu", ["URL Scanner", "Model Comparison", "Dataset", "Graphs"]
)


def load_metadata():
    path = MODELS / "metadata.json"
    return json.loads(path.read_text()) if path.exists() else {}


metadata = load_metadata()

if not metadata:
    st.warning("Models are not trained yet.")
    if st.button("Train models"):
        with st.spinner("Training..."):
            train_models()
        st.success("Training complete. Reload the page.")
    st.stop()


# ---------------------------------------------------------------
# Helpers for the scanner page
# ---------------------------------------------------------------
EXAMPLES = [
    ("✅ Try: Google", "https://www.google.com"),
    ("✅ Try: Wikipedia", "https://www.wikipedia.org"),
    ("🚨 Try: Fake bank link", "http://198.51.100.12/verify/account"),
    ("🚨 Try: Fake PayPal", "http://paypal-login.example.net/confirm"),
    ("🚨 Try: Tricky @ link", "https://example.com@evil.example.net/login"),
]

# technical reason -> simple sentence anyone can understand
SIMPLE_REASONS = {
    "IP address used as host": "🔢 The address is only numbers. Real websites use names, not numbers.",
    "No HTTPS": "🔓 The connection is not secure (no padlock).",
    "Suspicious keyword in URL": "⚠️ It has words like login, verify or urgent, which scammers like to use.",
    "@ symbol in URL": "🎭 It has an @ sign, a trick used to hide the real website.",
    "URL encoding used": "🧩 It has hidden coded characters to confuse you.",
    "Long URL": "📏 The link is very long. Scammers hide things inside long links.",
}


def set_example(link):
    st.session_state["url_box"] = link
    st.session_state["run_scan"] = True


def start_scan():
    st.session_state["run_scan"] = True


def get_verdict(danger):
    """danger = phishing probability in percent (0-100)."""
    if danger < 25:
        return {
            "title": "SAFE", "icon": "✅", "color": "#1b9e5a",
            "line": "This link looks safe.",
            "advice": ["You can open it, but still check the website name.",
                       "Never share your password, OTP or card number unless you are sure."],
        }
    if danger < 50:
        return {
            "title": "BE CAREFUL", "icon": "⚠️", "color": "#e6a100",
            "line": "This link looks a little suspicious.",
            "advice": ["Do not open it if you do not know who sent it.",
                       "Type the website name yourself in the browser instead.",
                       "Never enter your password or OTP here."],
        }
    return {
        "title": "DANGEROUS", "icon": "🚫", "color": "#e5384f",
        "line": "This link is probably a scam.",
        "advice": ["Do NOT open this link.",
                   "Do NOT enter any password, OTP, card or bank details.",
                   "Delete the message and tell your family and friends.",
                   "If you already entered details, contact your bank immediately."],
    }


def show_result(result):
    danger = result["phishing_probability"]
    safe = round(100 - danger, 1)
    v = get_verdict(danger)

    st.markdown(
        f"""
        <div style="border:3px solid {v['color']}; background:{v['color']}22;
                    border-radius:16px; padding:28px; text-align:center; margin:12px 0;">
            <div style="font-size:64px; line-height:1;">{v['icon']}</div>
            <div style="font-size:42px; font-weight:800; color:{v['color']};">{v['title']}</div>
            <div style="font-size:20px; margin-top:6px;">{v['line']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    col1.metric("🛡️ Safety score", f"{safe}%")
    col2.metric("☠️ Scam chance", f"{danger}%")
    st.progress(int(safe), text=f"Safety meter: {safe}% safe")

    st.subheader("Why did we say this?")
    reasons = result["reasons"]
    features = result["features"]
    if reasons:
        for r in reasons:
            st.write(SIMPLE_REASONS.get(r, "⚠️ " + r))
    else:
        st.write("✅ No warning signs found in this link.")
    if features["uses_https"]:
        st.write("🔒 The connection is secure (padlock).")

    st.subheader("What should I do?")
    for tip in v["advice"]:
        st.write("👉", tip)

    st.caption(
        f"Checked by the {result['model']} model. We only look at the text of the link and never "
        "open it. No tool is 100% perfect, so stay careful online."
    )

    with st.expander("Technical details (for teachers / reviewers)"):
        st.table(pd.DataFrame(features, index=["value"]).T)


# ---------------------------------------------------------------
# Page 1: URL Scanner
# ---------------------------------------------------------------
if page == "URL Scanner":
    st.header("Is this link safe?")
    st.write("Paste any link you received (SMS, WhatsApp, email) and we will tell you if it is safe. "
             "**We never open the link.**")

    st.text_input("Paste the link here", key="url_box", placeholder="https://example.com/login")
    st.button("🔍 Check this link", type="primary", on_click=start_scan, use_container_width=True)

    st.write("**Not sure? Click an example:**")
    cols = st.columns(len(EXAMPLES))
    for col, (label, link) in zip(cols, EXAMPLES):
        col.button(label, on_click=set_example, args=(link,), use_container_width=True)

    if st.session_state.get("run_scan"):
        st.session_state["run_scan"] = False
        link = st.session_state.get("url_box", "").strip()
        if not link:
            st.warning("Please paste a link first.")
        else:
            try:
                show_result(predict_url(link))
            except Exception as error:
                st.error(str(error))


# ---------------------------------------------------------------
# Page 2: Model Comparison
# ---------------------------------------------------------------
elif page == "Model Comparison":
    st.header("Model Comparison")

    models = metadata.get("models", {})
    rows = dict(models)
    if metadata.get("neural_network"):
        rows["Neural Network (MLP)"] = metadata["neural_network"]

    if rows:
        st.subheader("Test set results")
        st.dataframe(pd.DataFrame(rows).T, use_container_width=True)

        st.subheader("5-fold cross-validation (F1)")
        cv = metadata.get("cross_validation", {})
        if cv:
            st.dataframe(pd.DataFrame(cv).T, use_container_width=True)

        st.write("**Best ML model:**", metadata.get("best_model"))
        st.write("**Tuned parameters:**", metadata.get("best_params", {}))
    else:
        st.info("Train the models first.")

    report_file = REPORTS / "classification_report.txt"
    if report_file.exists():
        with st.expander("Classification report (best model)"):
            st.code(report_file.read_text(encoding="utf-8"))

    wrong_file = REPORTS / "misclassified_urls.csv"
    if wrong_file.exists():
        with st.expander("Misclassified test URLs"):
            wrong = pd.read_csv(wrong_file)
            if wrong.empty:
                st.write("No misclassified URLs in the test set.")
            else:
                st.dataframe(wrong, use_container_width=True)


# ---------------------------------------------------------------
# Page 3: Dataset
# ---------------------------------------------------------------
elif page == "Dataset":
    st.header("Dataset")
    data = ensure_dataset()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total URLs", len(data))
    col2.metric("Legitimate", int((data.label == 0).sum()))
    col3.metric("Phishing", int((data.label == 1).sum()))

    st.subheader("Browse the data")
    choice = st.radio("Show", ["All", "Legitimate only", "Phishing only"], horizontal=True)
    shown = data
    if choice == "Legitimate only":
        shown = data[data.label == 0]
    elif choice == "Phishing only":
        shown = data[data.label == 1]

    table = shown.copy()
    table["type"] = table["label"].map({0: "Legitimate", 1: "Phishing"})
    st.dataframe(table[["url", "type"]], use_container_width=True, height=420)

    st.caption("Label 0 = legitimate, label 1 = phishing.")


# ---------------------------------------------------------------
# Page 4: Graphs
# ---------------------------------------------------------------
else:
    st.header("Graphs")
    images = sorted(GRAPHS.glob("*.png"))

    if not images:
        st.info("No graphs found. Run `python train_models.py` first.")
    else:
        for i in range(0, len(images), 2):
            columns = st.columns(2, gap="large")
            for column, image in zip(columns, images[i:i + 2]):
                with column:
                    st.image(
                        str(image),
                        caption=image.stem.replace("_", " ").title(),
                        use_container_width=True,
                    )