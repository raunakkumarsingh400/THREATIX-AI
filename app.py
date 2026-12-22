"""THREATIX - user dashboard and admin console (Streamlit). All ML/DB logic stays in model.py / database.py."""
import html
import json
import os
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from string import Template

import plotly.graph_objects as go
import streamlit as st
from PIL import Image

import config
import database
import model

LOGO = config.ASSETS_DIR / "logo.png"
st.set_page_config(page_title="THREATIX", page_icon=Image.open(LOGO) if LOGO.exists() else "🛡️", layout="wide")
database.init_db()

ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "").strip()      # no default: admin stays locked until set in .env
ADMIN_NAME = os.getenv("ADMIN_NAME", "Admin").strip() or "Admin"
ADMIN_ROUTE = st.query_params.get("admin", "").lower() in ("1", "true", "yes")
IS_ADMIN = ADMIN_ROUTE and bool(st.session_state.get("admin_auth"))

DARK = dict(bg="#050A18", side="#070E22", card="#0B1530", card2="#101C3F", line="#1A2A57", txt="#EAF0FF", muted="#8FA0C8",
            hero="linear-gradient(110deg,#0B1F63 0%,#08123A 55%,#0A2A78 100%)", input="#08112B")
LIGHT = dict(bg="#F2F6FD", side="#FFFFFF", card="#FFFFFF", card2="#EEF3FC", line="#D5DFF2", txt="#0F172A", muted="#55657F",
             hero="linear-gradient(110deg,#DCE8FF 0%,#EEF4FF 55%,#CFE0FF 100%)", input="#F7F9FE")
T = DARK if st.session_state.get("dark", True) else LIGHT
BLUE, CYAN, PURPLE, GREEN, AMBER, RED = "#2F7BFF", "#22D3EE", "#8B5CF6", "#10D9A0", "#F5B63C", "#F0556A"
LABEL_COLOR = {"Legitimate": GREEN, "Benign": GREEN, "Suspicious": AMBER, "Phishing": RED, "Defacement": "#FB923C", "Malware": "#EF4444"}
LEVEL_COLOR = {"Low": GREEN, "Medium": AMBER, "High": "#FB923C", "Critical": RED}
THREAT, SAFE = {"Phishing", "Defacement", "Malware"}, {"Legitimate", "Benign"}

CSS = Template("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp { font-family:'Inter',sans-serif; color:$txt; }
.stApp { background:$bg; }
header[data-testid="stHeader"] { background:transparent; }
.block-container { padding-top:1rem; max-width:1280px; }
section[data-testid="stSidebar"] { background:$side; border-right:1px solid $line; }
section[data-testid="stSidebar"] .stRadio label { padding:11px 14px; border-radius:10px; width:100%; transition:background .15s; font-weight:500; }
section[data-testid="stSidebar"] .stRadio label:hover { background:$card2; }
section[data-testid="stSidebar"] .stRadio label:has(input:checked) { background:$blue; color:#fff; box-shadow:0 0 18px rgba(47,123,255,.45); }
section[data-testid="stSidebar"] .stRadio label > div:first-child { display:none; }
.brand { font-size:1.35rem; font-weight:800; letter-spacing:.04em; text-align:center; margin:-4px 0 18px; }
.brand b { color:$cyan; }
.hero { background:$hero; border:1px solid $line; border-radius:18px; padding:30px 34px; margin-bottom:18px; }
.hero h1 { margin:0; font-size:2.3rem; font-weight:800; } .hero h1 span { color:$cyan; }
.hero p { margin:6px 0 0; color:$muted; font-size:1.05rem; }
.panel { background:$card; border:1px solid $line; border-radius:16px; padding:18px 20px; }
.kpi { background:$card; border:1px solid $line; border-radius:14px; padding:16px 18px; display:flex; gap:14px; align-items:center; }
.kpi .ic { width:46px; height:46px; border-radius:12px; display:flex; align-items:center; justify-content:center; font-size:1.3rem; }
.kpi .n { font-size:1.7rem; font-weight:800; line-height:1.1; } .kpi .l { color:$muted; font-size:.82rem; }
.st-key-p_recent, .st-key-p_stats, .st-key-p_tip { background:$card; border:1px solid $line; border-radius:16px; padding:16px 18px; }
.st-key-card_email, .st-key-card_url, .st-key-card_link { background:$card; border:1px solid $line; border-radius:18px; padding:18px 18px 8px; }
.st-key-card_email { border-color:rgba(47,123,255,.55); box-shadow:0 0 24px rgba(47,123,255,.12); }
.st-key-card_url { border-color:rgba(139,92,246,.55); box-shadow:0 0 24px rgba(139,92,246,.12); }
.st-key-card_link { border-color:rgba(16,217,160,.55); box-shadow:0 0 24px rgba(16,217,160,.12); }
.st-key-card_email button { background:linear-gradient(90deg,#0A84FF,#2F7BFF); }
.st-key-card_url button { background:linear-gradient(90deg,#6D4AF2,#8B5CF6); }
.st-key-card_link button { background:linear-gradient(90deg,#0FC99A,#10D9A0); color:#04251D!important; }
.chead { display:flex; gap:12px; align-items:center; margin-bottom:10px; }
.chead .ic { font-size:1.6rem; } .chead b { font-size:1.1rem; } .chead div div { color:$muted; font-size:.85rem; }
.stButton > button { color:#fff; border:0; border-radius:10px; font-weight:600; background:$blue; transition:filter .15s, transform .15s; }
.stButton > button:hover { filter:brightness(1.12); transform:translateY(-1px); color:#fff; }
.stTextArea textarea, .stTextInput input, .stSelectbox > div > div { background:$input!important; border:1px solid $line!important; color:$txt!important; border-radius:10px; }
.muted { color:$muted; font-size:.85rem; }
.badge { display:inline-block; font-size:.74rem; font-weight:600; padding:3px 10px; border-radius:8px; }
.pill { display:inline-flex; align-items:center; gap:6px; font-size:.78rem; color:$muted; border:1px solid $line; border-radius:999px; padding:5px 12px; }
.dot { width:8px; height:8px; border-radius:50%; display:inline-block; }
.avatar { display:inline-flex; width:36px; height:36px; border-radius:50%; background:$blue; color:#fff; align-items:center; justify-content:center; font-weight:700; }
.meter { height:8px; background:$line; border-radius:6px; overflow:hidden; margin-top:6px; } .meter > div { height:100%; border-radius:6px; }
.verdict { font-size:1.9rem; font-weight:800; }
table.t { width:100%; border-collapse:collapse; font-size:.86rem; } table.t th { text-align:left; color:$muted; font-weight:500; padding:8px 6px; }
table.t td { padding:9px 6px; border-top:1px solid $line; }
mark { background:rgba(245,182,60,.25); color:#F5B63C; border-radius:4px; padding:0 3px; }
.chip { display:inline-block; font-size:.78rem; padding:3px 10px; border-radius:999px; border:1px solid $line; margin:2px 6px 2px 0; }
.ai-tag { color:$purple; font-size:.78rem; font-weight:600; }
</style>""")
st.markdown(CSS.safe_substitute(**T, blue=BLUE, cyan=CYAN, purple=PURPLE), unsafe_allow_html=True)

# ------------------------------- helpers ------------------------------- #
def badge(text: str, color: str) -> str:
    return f"<span class='badge' style='background:{color}26;color:{color};border:1px solid {color}66'>{html.escape(text)}</span>"


def verdict_color(label: str) -> str:
    return LABEL_COLOR.get(label, BLUE)


def fig_style(fig, h=280):
    fig.update_layout(height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=T["txt"], family="Inter"),
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(gridcolor=T["line"])
    fig.update_yaxes(gridcolor=T["line"])
    return fig


def since(rows: list, period: str) -> list:
    days = {"Last 7 days": 7, "Last 30 days": 30}.get(period)
    if not days:
        return rows
    cut = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
    return [r for r in rows if r["ts"] >= cut]


def counts(rows: list) -> dict:
    c = Counter(r["prediction"] for r in rows)
    threats, safe = sum(c[k] for k in THREAT), sum(c[k] for k in SAFE)
    return {"total": len(rows), "threats": threats, "safe": safe, "suspicious": c["Suspicious"],
            "email": sum(r["input_type"].startswith("Email") for r in rows), "url": sum(r["input_type"] == "URL" for r in rows),
            "link": sum(r["input_type"] == "Link" for r in rows)}


def card_head(icon: str, title: str, desc: str):
    st.markdown(f"<div class='chead'><span class='ic'>{icon}</span><div><b>{title}</b><div>{desc}</div></div></div>", unsafe_allow_html=True)


def empty(msg: str):
    st.markdown(f"<div class='panel muted'>{msg}</div>", unsafe_allow_html=True)


def recent_table(rows: list, n: int = 6) -> str:
    if not rows:
        return "<div class='muted'>No scans yet. Run a scan and it will appear here.</div>"
    body = "".join(f"<tr><td>{html.escape(r['input_type'])}</td><td>{html.escape(r['engine'])}</td><td>{badge(r['prediction'], verdict_color(r['prediction']))}</td>"
                   f"<td class='muted'>{r['ts'][5:16]} UTC</td></tr>" for r in rows[:n])
    return f"<table class='t'><tr><th>Type</th><th>Engine</th><th>Result</th><th>Time</th></tr>{body}</table>"


def run_engine(engine: str, value: str):
    try:
        return model.PREDICTORS[engine](value), None
    except (ValueError, model.ModelUnavailable) as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"Unexpected error in {config.ENGINES[engine]['title']}: {exc}"


def highlight(text: str, phrases: list) -> str:
    out = html.escape(text[:1200])
    for ph in sorted(set(phrases), key=len, reverse=True):
        if ph:
            out = re.sub(re.escape(html.escape(ph)), lambda m: f"<mark>{m.group(0)}</mark>", out, flags=re.I)
    return out


def render_result(res: dict, text: str = "", ai: bool = False):
    col, lc = verdict_color(res["label"]), LEVEL_COLOR[res["risk_level"]]
    st.markdown(f"<div class='muted'>Engine: {res['engine_name']} · model: {res['model']}</div>", unsafe_allow_html=True)
    a, b, c = st.columns([1.3, 1, 1])
    a.markdown(f"<div class='panel'><div class='muted'>Classification</div><div class='verdict' style='color:{col}'>{res['label']}</div>"
               f"<div class='muted'>Risk level: <b style='color:{lc}'>{res['risk_level']}</b></div></div>", unsafe_allow_html=True)
    b.markdown(f"<div class='panel'><div class='muted'>Risk score</div><div class='verdict'>{res['risk_score']:.0f}<span class='muted'>/100</span></div>"
               f"<div class='meter'><div style='width:{res['risk_score']}%;background:{lc}'></div></div></div>", unsafe_allow_html=True)
    c.markdown(f"<div class='panel'><div class='muted'>Model confidence</div><div class='verdict'>{res['confidence']*100:.0f}%</div>"
               f"<div class='meter'><div style='width:{res['confidence']*100}%;background:{CYAN}'></div></div></div>", unsafe_allow_html=True)
    st.caption("Confidence is how strongly the model favours its top class. It is not a guarantee that the input is malicious or safe.")
    if text and res.get("phrases"):
        st.markdown(f"<div class='panel'><div class='muted'>Flagged phrases</div><div style='margin-top:6px'>{highlight(text, res['phrases'])}</div></div>", unsafe_allow_html=True)
    l, r = st.columns(2)
    with l:
        st.markdown("**Threat indicators**")
        if res["indicators"]:
            for i in res["indicators"]:
                sc = {"high": RED, "medium": AMBER, "low": T["muted"]}[i["severity"]]
                st.markdown(f"<div class='panel' style='padding:10px 14px;margin-bottom:8px'><span class='dot' style='background:{sc}'></span> <b>{html.escape(i['name'])}</b>"
                            f"<div class='muted'>{html.escape(i['why'])}</div></div>", unsafe_allow_html=True)
        else:
            st.caption("No rule-based indicators found. Rules never override the ML result.")
    with r:
        if res.get("terms"):
            st.markdown("**Terms pushing toward phishing**")
            st.markdown("".join(f"<span class='chip'>{html.escape(t['term'])}</span>" for t in res["terms"]), unsafe_allow_html=True)
        if res.get("class_probabilities"):
            st.markdown("**Class probabilities**")
            fig = go.Figure(go.Bar(x=list(res["class_probabilities"].values()), y=list(res["class_probabilities"].keys()), orientation="h", marker_color=BLUE))
            st.plotly_chart(fig_style(fig, 190), use_container_width=True)
        if res.get("characteristics"):
            st.markdown("**URL characteristics** (static, not a reputation check)")
            st.markdown("".join(f"<span class='chip'>{k.replace('_', ' ')}: {v}</span>" for k, v in res["characteristics"].items()), unsafe_allow_html=True)
    st.markdown(f"<div class='panel'><div class='muted'>Recommended action</div>{model.recommended_action(res)}</div>", unsafe_allow_html=True)
    if ai:
        with st.spinner("Asking Gemini to explain..."):
            txt, err = model.gemini_explain(res)
        if txt:
            st.markdown("<div class='ai-tag'>AI-generated explanation (Gemini). The detection above comes from the ML model.</div>", unsafe_allow_html=True)
            st.markdown(txt)
            return
        st.caption(f"{err} Showing the built-in explanation.")
    st.markdown(model.fallback_explanation(res))


# ------------------------------- scanning ------------------------------- #
def scan_email(text: str, upload):
    if upload is not None:
        text = upload.getvalue()[:200000].decode("utf-8", "replace")
    with st.spinner("Analysing..."):
        res, err = run_engine("email", text)
    if err:
        st.session_state["result"] = ("error", err)
        return
    database.add_scan(res, "Email/Message", model.fallback_explanation(res), text)
    st.session_state["result"] = ("email", res, text)


def scan_url(url: str):
    out = {}
    with st.spinner("Inspecting with both URL engines..."):
        for e in ("url_features", "malicious_url"):
            res, err = run_engine(e, url)
            out[e] = (res, err)
            if res:
                database.add_scan(res, "URL", model.fallback_explanation(res))
    st.session_state["result"] = ("url", out)


def scan_links(raw: str):
    links = list(dict.fromkeys(l.strip() for l in raw.splitlines() if l.strip()))[:20]
    if not links:
        st.session_state["result"] = ("error", "Paste at least one link (one per line).")
        return
    rows = []
    with st.spinner(f"Analysing {len(links)} link(s)..."):
        for u in links:
            row = {"Link": u[:70]}
            for e, col in (("url_features", "URL Feature engine"), ("malicious_url", "Malicious URL engine")):
                res, err = run_engine(e, u)
                row[col] = f"{res['label']} ({res['risk_score']:.0f})" if res else "Invalid / unavailable"
                if res:
                    database.add_scan(res, "Link", model.fallback_explanation(res))
            rows.append(row)
    st.session_state["result"] = ("links", rows)


def scanner_cards():
    ai_ok = bool(config.GEMINI_API_KEY)
    st.checkbox("Add Gemini AI explanation to results", value=ai_ok, disabled=not ai_ok, key="use_ai")
    c1, c2, c3 = st.columns(3)
    with c1, st.container(key="card_email"):
        card_head("✉️", "Email Scanner", "Check if your email is safe or suspicious.")
        text = st.text_area("Email", key="email_in", height=100, label_visibility="collapsed", placeholder="Paste email content here...")
        up = st.file_uploader("Upload", type=["txt", "eml"], key="email_file", label_visibility="collapsed")
        if st.button("🔍  Scan Email", key="b_email", use_container_width=True):
            scan_email(text, up)
    with c2, st.container(key="card_url"):
        card_head("🌐", "URL Scanner", "Check any link for malicious activity.")
        url = st.text_input("URL", key="url_in", label_visibility="collapsed", placeholder="Enter URL here...")
        st.caption("Static analysis only. The URL is never opened.")
        if st.button("🔍  Scan URL", key="b_url", use_container_width=True):
            scan_url(url)
    with c3, st.container(key="card_link"):
        card_head("🔗", "Link Analyzer", "Analyze multiple links at once (max 20).")
        links = st.text_area("Links", key="links_in", height=100, label_visibility="collapsed", placeholder="Paste links (one per line)...")
        if st.button("🔍  Analyze Links", key="b_links", use_container_width=True):
            scan_links(links)
    show_result()


def show_result():
    r = st.session_state.get("result")
    if not r:
        return
    st.write("")
    st.markdown("### Scan result")
    ai = bool(st.session_state.get("use_ai", False)) and bool(config.GEMINI_API_KEY)
    if r[0] == "error":
        st.error(r[1])
    elif r[0] == "email":
        render_result(r[1], r[2], ai)
    elif r[0] == "url":
        ok = [x for x, _ in r[1].values() if x]
        if len(ok) == 2 and (ok[0]["label"] in THREAT | {"Suspicious"}) != (ok[1]["label"] in THREAT | {"Suspicious"}):
            st.warning(f"The engines disagree: {ok[0]['engine_name']} says {ok[0]['label']}, {ok[1]['engine_name']} says {ok[1]['label']}. "
                       "They use different datasets and no combined verdict is given. Treat the URL with caution.")
        tabs = st.tabs([config.ENGINES[e]["title"] for e in r[1]])
        for tab, (e, (res, err)) in zip(tabs, r[1].items()):
            with tab:
                st.error(err) if err else render_result(res, "", ai)
    else:
        st.dataframe(r[1], use_container_width=True, hide_index=True)
        st.caption("Each cell shows the verdict and a 0-100 risk score from that engine. Engines are never merged.")


# ------------------------------- dashboard parts ------------------------------- #
def donut(rows: list):
    c = counts(rows)
    if not rows:
        empty("No scans in this period yet.")
        return
    fig = go.Figure(go.Pie(labels=["Safe", "Suspicious", "Threats"], values=[c["safe"], c["suspicious"], c["threats"]], hole=.72,
                           marker_colors=[GREEN, AMBER, RED], sort=False))
    pct = c["threats"] / max(c["total"], 1) * 100
    fig.update_layout(annotations=[dict(text=f"<b>{pct:.0f}%</b><br>Threats", showarrow=False, font=dict(size=18, color=T["txt"]))])
    st.plotly_chart(fig_style(fig, 250), use_container_width=True)


def daily_bars(rows: list):
    days = sorted({r["ts"][:10] for r in rows})[-14:]
    if not days:
        empty("No scan data yet, so there is nothing to chart.")
        return
    fig = go.Figure()
    fig.add_bar(name="Safe", x=days, y=[sum(r["ts"][:10] == d and r["prediction"] in SAFE for r in rows) for d in days], marker_color=BLUE)
    fig.add_bar(name="Threats", x=days, y=[sum(r["ts"][:10] == d and r["prediction"] in THREAT for r in rows) for d in days], marker_color=RED)
    fig.add_bar(name="Suspicious", x=days, y=[sum(r["ts"][:10] == d and r["prediction"] == "Suspicious" for r in rows) for d in days], marker_color=AMBER)
    fig.update_layout(barmode="group")
    st.plotly_chart(fig_style(fig, 260), use_container_width=True)


TIPS = ["Avoid clicking links in messages from unknown senders. Type the website address yourself instead.",
        "Banks and services never ask for your password or OTP by email, SMS or phone.",
        "Check the sender's real address, not just the display name.",
        "Urgent deadlines ('act within 24 hours') are a common pressure tactic.",
        "Hover over a link to see where it really goes before you click.",
        "Turn on two-step verification so a stolen password alone is not enough.",
        "Be careful with unexpected attachments, especially .zip, .exe and macro-enabled Office files."]


def page_user_dashboard():
    st.markdown("<div class='hero'><h1>Stay Safe <span>Online</span></h1><p>Detect. Analyze. Protect.</p></div>", unsafe_allow_html=True)
    scanner_cards()
    st.write("")
    rows = database.query_scans()
    a, b, c = st.columns([1.3, 1.1, 0.9])
    with a, st.container(key="p_recent"):
        st.markdown("**🕘 Recent Scans**")
        st.markdown(recent_table(rows, 5), unsafe_allow_html=True)
    with b, st.container(key="p_stats"):
        h1, h2 = st.columns([1.2, 1])
        h1.markdown("**📊 Threat Statistics**")
        per = h2.selectbox("Period", ["Last 7 days", "Last 30 days", "All time"], key="period", label_visibility="collapsed")
        donut(since(rows, per))
    with c, st.container(key="p_tip"):
        st.markdown("**💡 Security Tip**")
        st.markdown(f"<div style='margin:8px 0'>{TIPS[datetime.now().timetuple().tm_yday % len(TIPS)]}</div>", unsafe_allow_html=True)
        st.caption("More tips are under Security Tips in the menu.")


def page_admin_dashboard():
    st.markdown(f"<div class='hero'><h1>Welcome Back, <span>{html.escape(ADMIN_NAME)}</span>!</h1><p>Detect. Analyze. Protect.</p></div>", unsafe_allow_html=True)
    rows = database.query_scans()
    c = counts(rows)
    rate = c["threats"] / c["total"] * 100 if c["total"] else 0
    for col, (ic, n, l, color) in zip(st.columns(4), [("✉️", c["email"], "Emails Scanned", BLUE), ("🔗", c["url"], "URLs Scanned", PURPLE),
                                                     ("🔗", c["link"], "Links Analyzed", GREEN), ("🛡️", f"{rate:.1f}%", "Flagged as Threat (stored scans)", AMBER)]):
        col.markdown(f"<div class='kpi'><div class='ic' style='background:{color}26'>{ic}</div><div><div class='n'>{n}</div><div class='l'>{l}</div></div></div>", unsafe_allow_html=True)
    st.write("")
    ready = sum(model.engine_status(e)["state"] == "ready" for e in config.ENGINES)
    try:
        database.query_scans()
        db_ok = True
    except Exception:
        db_ok = False
    a, b = st.columns([1.5, 1])
    with a:
        st.markdown("**🕘 Recent Scans**")
        st.markdown(f"<div class='panel'>{recent_table(rows, 6)}</div>", unsafe_allow_html=True)
        st.write("")
        st.markdown("**📊 Threat Analytics**")
        daily_bars(rows)
    with b:
        st.markdown("**🛡️ Security Status**")
        fig = go.Figure(go.Pie(values=[ready, 3 - ready], hole=.78, marker_colors=[GREEN, T["line"]], sort=False, textinfo="none", hoverinfo="skip"))
        fig.update_layout(annotations=[dict(text=f"<b>{ready}/3</b><br>Engines ready", showarrow=False, font=dict(size=17, color=T["txt"]))], showlegend=False)
        st.plotly_chart(fig_style(fig, 230), use_container_width=True)
        db_name = "MongoDB Atlas" if getattr(config, "MONGO_URI", "") else "Local SQLite"
        for ok, label in [(ready == 3, f"AI models trained ({ready}/3)"), (db_ok, f"Database connected ({db_name})"),
                          (bool(config.GEMINI_API_KEY), "Gemini explanations configured"), (bool(ADMIN_PASSWORD), "Admin password set")]:
            st.markdown(f"<div class='muted'>{'✅' if ok else '⚠️'} {label}</div>", unsafe_allow_html=True)


def page_history():
    c1, c2, c3 = st.columns([2, 1, 1])
    q = c1.text_input("Search", value=st.session_state.get("gsearch", ""), placeholder="indicator, engine, result")
    pred = c2.selectbox("Result", ["All", "Phishing", "Suspicious", "Legitimate", "Benign", "Defacement", "Malware"])
    sort = c3.selectbox("Sort", ["Newest", "Oldest", "Highest risk", "Lowest risk"])
    rows = database.query_scans(q, pred, sort)
    if not rows:
        empty("No matching scans.")
        return
    st.dataframe([{"ID": r["id"], "Time (UTC)": r["ts"], "Input": r["input_type"], "Engine": r["engine"], "Result": r["prediction"], "Risk": r["risk_level"],
                   "Score": r["risk_score"], "Confidence": round(r["confidence"], 3)} for r in rows], use_container_width=True, hide_index=True)
    sid = st.selectbox("Scan details", [r["id"] for r in rows])
    r = next(x for x in rows if x["id"] == sid)
    st.markdown(f"<div class='panel'>{badge(r['prediction'], verdict_color(r['prediction']))} {r['risk_level']} risk · {html.escape(r['engine'])}"
                f"<div class='muted'>Indicators: {html.escape(', '.join(json.loads(r['indicators'])) or 'none')}</div>"
                f"<div style='margin-top:8px'>{html.escape(r['explanation'])}</div></div>", unsafe_allow_html=True)


def page_analytics():
    rows = database.query_scans(sort="Oldest")
    if not rows:
        empty("No stored scans yet, so there is nothing to chart. Run a scan first.")
    else:
        a, b = st.columns(2)
        with a:
            st.markdown("**Scans per day**")
            daily_bars(rows)
        with b:
            st.markdown("**Risk-level distribution**")
            lv = Counter(r["risk_level"] for r in rows)
            fig = go.Figure(go.Bar(x=list(LEVEL_COLOR), y=[lv[k] for k in LEVEL_COLOR], marker_color=list(LEVEL_COLOR.values())))
            st.plotly_chart(fig_style(fig, 260), use_container_width=True)
        st.markdown("**Results by class**")
        pr = Counter(r["prediction"] for r in rows)
        st.plotly_chart(fig_style(go.Figure(go.Bar(x=list(pr), y=list(pr.values()), marker_color=[verdict_color(k) for k in pr])), 240), use_container_width=True)
    if IS_ADMIN:
        st.markdown("**Model comparison (held-out test set, macro-F1)**")
        for e, spec in config.ENGINES.items():
            s = model.engine_status(e)
            if s["state"] == "ready":
                comp = [m for m in s["meta"]["comparison"] if "error" not in m]
                fig = go.Figure(go.Bar(x=[m["model"] for m in comp], y=[m["macro_f1"] for m in comp], marker_color=PURPLE))
                fig.update_layout(title=spec["title"], yaxis_range=[0, 1])
                st.plotly_chart(fig_style(fig, 230), use_container_width=True)


def page_tips():
    for i, t in enumerate(TIPS, 1):
        st.markdown(f"<div class='panel' style='margin-bottom:10px'><b>Tip {i}</b><div class='muted' style='font-size:.95rem'>{t}</div></div>", unsafe_allow_html=True)


def page_about():
    st.markdown("<div class='panel'><b>THREATIX</b><div class='muted'>Phishing and malicious-URL detection with three independent ML engines "
                "(email text, URL features, raw malicious URL). Results are probabilistic, URLs are inspected statically and never opened, "
                "and Gemini only explains the ML result.</div></div>", unsafe_allow_html=True)


def page_models():
    for e, spec in config.ENGINES.items():
        s = model.engine_status(e)
        with st.expander(f"{spec['title']}  ·  {'trained' if s['state'] == 'ready' else 'not trained'}", expanded=(s["state"] == "ready")):
            st.caption(f"Dataset files found: {', '.join(s['files']) or 'none in dataset/'}")
            if st.button("Train / retrain", key=f"train_{e}"):
                with st.spinner("Training and comparing models. Large datasets can take several minutes..."):
                    try:
                        model.train(e)
                        st.rerun()
                    except model.DatasetError as exc:
                        st.error(str(exc))
                    except Exception as exc:
                        st.error(f"Training failed: {exc}")
            if s["state"] != "ready":
                st.info(s["error"])
                continue
            m, mt = s["meta"], s["meta"]["metrics"]
            st.markdown(f"**Active model:** {m['selected']} · trained {m['trained_at']} UTC · {m['features']} · split {m['split']}")
            st.caption(f"Selection rule: {m['selection_rule']}. These are test-set results, not live predictions.")
            for col, (n, v) in zip(st.columns(5), [("Accuracy", mt["accuracy"]), ("Macro precision", mt["macro_precision"]), ("Macro recall", mt["macro_recall"]),
                                                   ("Macro F1", mt["macro_f1"]), ("Weighted F1", mt["weighted_f1"])]):
                col.metric(n, f"{v:.3f}")
            a, b = st.columns(2)
            fig = go.Figure(go.Heatmap(z=mt["confusion_matrix"], x=mt["labels"], y=mt["labels"], colorscale=[[0, T["card"]], [1, BLUE]],
                                       text=mt["confusion_matrix"], texttemplate="%{text}"))
            fig.update_layout(title="Confusion matrix", xaxis_title="Predicted", yaxis_title="Actual")
            a.plotly_chart(fig_style(fig, 300), use_container_width=True)
            b.dataframe([{"Class": c, "Precision": round(v["precision"], 3), "Recall": round(v["recall"], 3), "F1": round(v["f1-score"], 3), "Support": int(v["support"])}
                         for c, v in mt["per_class"].items()], hide_index=True, use_container_width=True)
            st.dataframe([{"Model": c["model"], "Macro F1": round(c.get("macro_f1", 0), 3), "Accuracy": round(c.get("accuracy", 0), 3),
                           "Phishing recall": round(c.get("recall_pos", 0), 3), "Note": c.get("error", "")} for c in m["comparison"]], hide_index=True, use_container_width=True)
            d = m["dataset"]
            st.json({k: v for k, v in d.items() if k not in ("notes", "extractor_agreement")}, expanded=False)
            for n in d["notes"] + m["limitations"]:
                st.caption("• " + n)


def page_settings():
    st.markdown("**Connections**")
    st.write("Gemini: " + ("configured (key hidden)" if config.GEMINI_API_KEY else "not configured. Add GEMINI_API_KEY to .env and restart."))
    st.write("Database: " + ("MongoDB Atlas" if getattr(config, "MONGO_URI", "") else "local SQLite"))
    st.markdown("**Privacy**")
    keep = st.toggle("Store an 80-character preview of scanned emails in history", value=database.get_setting("store_preview") == "1")
    if keep != (database.get_setting("store_preview") == "1"):
        database.set_setting("store_preview", "1" if keep else "0")
        st.rerun()
    st.caption("Off by default.")
    st.markdown("**Scan history**")
    sure = st.checkbox("I understand this permanently deletes all stored scans")
    if st.button("Delete all history", disabled=not sure):
        database.clear_scans()
        st.success("History deleted.")


# ------------------------------- shell ------------------------------- #
USER_PAGES = {"🏠  Dashboard": page_user_dashboard, "🕘  Scan History": page_history, "📊  Analytics": page_analytics,
              "🛡️  Security Tips": page_tips, "ℹ️  About": page_about}
ADMIN_PAGES = {"🏠  Dashboard": page_admin_dashboard, "🔍  Scan Center": scanner_cards, "🕘  History": page_history, "📊  Analytics": page_analytics,
               "🧠  Model Training": page_models, "⚙️  Settings": page_settings, "ℹ️  About": page_about}


def goto_history():
    st.session_state["nav_admin"] = "🕘  History"


def admin_login():
    st.markdown("<div class='hero'><h1>Admin <span>Console</span></h1><p>Restricted area. Sign in to manage models, scans and settings.</p></div>", unsafe_allow_html=True)
    if not ADMIN_PASSWORD:
        st.warning("Admin access is disabled. Set ADMIN_PASSWORD in your .env file and restart the app.")
        return
    c, _ = st.columns([1, 1.5])
    pwd = c.text_input("Administrator password", type="password")
    if c.button("Sign in"):
        if pwd == ADMIN_PASSWORD:
            st.session_state["admin_auth"] = True
            st.rerun()
        st.error("Invalid password.")


with st.sidebar:
    if LOGO.exists():
        st.image(str(LOGO), width=130)
    st.markdown("<div class='brand'>THREAT<b>IX</b></div>", unsafe_allow_html=True)
    pages = ADMIN_PAGES if IS_ADMIN else USER_PAGES
    nav = st.radio("Navigation", list(pages), key="nav_admin" if IS_ADMIN else "nav", label_visibility="collapsed")
    if IS_ADMIN and st.button("Sign out", use_container_width=True):
        st.session_state["admin_auth"] = False
        st.query_params.clear()
        st.rerun()

top = st.columns([4, 1.6, 0.7, 1.6] if IS_ADMIN else [6, 0.7, 1.2], vertical_alignment="center")
if IS_ADMIN:
    top[0].text_input("Search", key="gsearch", placeholder="Search scans, threats or keywords (opens History)", label_visibility="collapsed", on_change=goto_history)
    top[1].markdown(f"<span class='pill'><span class='dot' style='background:{GREEN}'></span>System online</span>", unsafe_allow_html=True)
    top[2].toggle("☀️", value=True, key="dark")
    top[3].markdown(f"<span class='avatar'>{html.escape(ADMIN_NAME[:1].upper())}</span> &nbsp;<b>{html.escape(ADMIN_NAME)}</b>", unsafe_allow_html=True)
else:
    top[1].toggle("☀️", value=True, key="dark")
    top[2].markdown("<span class='avatar'>👤</span>", unsafe_allow_html=True)

if ADMIN_ROUTE and not IS_ADMIN:
    admin_login()
else:
    pages[nav]()
