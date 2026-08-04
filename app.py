"""
Hydraulic Pump Predictive Maintenance — Industry-Level Streamlit Dashboard
Full UI: KPI cards, live sensors, causal graph, uncertainty, decision engine,
         event timeline, alert center, maintenance log, export, SMS alerts.
"""
import streamlit as st

st.set_page_config(
    page_title="HydraulicPDM | Industrial Monitor",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

import time, datetime, json, io, os, sys
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

from core.pipeline     import InferencePipeline
from core.pomdp        import STATE_NAMES, ACTION_NAMES, STATE_COLORS
from utils.data_sim    import SensorSimulator, SENSOR_NAMES, NOMINAL_MEAN, NOMINAL_STD, SENSOR_UNITS
from utils.alerts      import AlertSystem

# ─────────────────────────── THEME CONSTANTS ────────────────────────────────
BG     = "#07090f"
CARD   = "#0d1117"
CARD2  = "#111827"
BORDER = "#1f2937"
AMBER  = "#f59e0b"
CYAN   = "#06b6d4"
GREEN  = "#10b981"
RED    = "#ef4444"
PURPLE = "#8b5cf6"
BLUE   = "#3b82f6"
MUTED  = "#6b7280"
TEXT   = "#f1f5f9"
TEXT2  = "#94a3b8"

STATE_CSS = ["#10b981","#3b82f6","#f59e0b","#8b5cf6","#ef4444"]
ACTION_CSS = ["#10b981","#f59e0b","#ef4444","#8b5cf6","#3b82f6"]

def _rgba(hex_color: str, alpha: float) -> str:
    """Convert '#RRGGBB' + alpha to 'rgba(r,g,b,a)'. Plotly's fillcolor
    validator does not accept 8-digit hex-with-alpha (e.g. '#06b6d415'),
    so this is used anywhere a semi-transparent fill is needed."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"
ACTION_ICON = ["▶","📅","⚠️","🔍","👤"]

# ─────────────────────────── GLOBAL CSS ─────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html,body,[class*="css"]{font-family:'Inter',sans-serif;background:#07090f;color:#f1f5f9;}
#MainMenu,footer,header,.stDeployButton{visibility:hidden;}
.block-container{padding:0 1.5rem 2rem!important;max-width:100%!important;}

/* Sidebar */
[data-testid="stSidebar"]{background:#0d1117!important;border-right:1px solid #1f2937!important;}
[data-testid="stSidebar"] *{color:#f1f5f9!important;}
[data-testid="stSidebar"] .stSelectbox>div>div{background:#111827!important;border:1px solid #1f2937!important;border-radius:6px!important;}

/* KPI cards */
.kpi-card{background:#0d1117;border:1px solid #1f2937;border-radius:10px;padding:16px 18px;position:relative;overflow:hidden;transition:border-color .2s;}
.kpi-card:hover{border-color:#374151;}
.kpi-label{font-size:10px;color:#6b7280;letter-spacing:1.2px;text-transform:uppercase;margin-bottom:6px;font-family:'JetBrains Mono',monospace;}
.kpi-value{font-size:26px;font-weight:700;line-height:1;margin-bottom:4px;}
.kpi-sub{font-size:11px;color:#6b7280;}
.kpi-accent{position:absolute;top:0;left:0;width:3px;height:100%;border-radius:10px 0 0 10px;}

/* Section headers */
.sec-head{display:flex;align-items:center;gap:8px;margin:20px 0 10px;padding-bottom:8px;border-bottom:1px solid #1f2937;}
.sec-title{font-size:13px;font-weight:600;letter-spacing:.5px;color:#f1f5f9;}
.sec-badge{font-size:9px;padding:2px 7px;border-radius:20px;font-family:'JetBrains Mono',monospace;text-transform:uppercase;}

/* Status bar */
.status-bar{display:flex;align-items:center;justify-content:space-between;background:#0d1117;border:1px solid #1f2937;border-radius:10px;padding:12px 20px;margin-bottom:16px;}
.status-dot{width:10px;height:10px;border-radius:50%;animation:pulse 2s infinite;}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1);}50%{opacity:.6;transform:scale(1.15);}}
.status-label{font-size:13px;font-weight:600;letter-spacing:.5px;}
.status-time{font-size:11px;color:#6b7280;font-family:'JetBrains Mono',monospace;}

/* Alert cards */
.alert-card{border-radius:8px;padding:10px 14px;margin-bottom:6px;border-left:3px solid;}
.alert-critical{background:#1a0a0a;border-color:#ef4444;}
.alert-warning{background:#1a140a;border-color:#f59e0b;}
.alert-info{background:#0a1a14;border-color:#10b981;}
.alert-title{font-size:12px;font-weight:600;margin-bottom:2px;}
.alert-msg{font-size:11px;color:#94a3b8;line-height:1.5;}
.alert-time{font-size:9px;color:#6b7280;font-family:'JetBrains Mono',monospace;margin-top:4px;}

/* Buttons */
.stButton>button{background:#111827!important;border:1px solid #374151!important;color:#f1f5f9!important;border-radius:6px!important;font-family:'Inter',sans-serif!important;font-size:12px!important;font-weight:500!important;padding:8px 16px!important;transition:all .2s!important;}
.stButton>button:hover{background:#1f2937!important;border-color:#6b7280!important;}
.btn-danger>button{border-color:#ef4444!important;color:#ef4444!important;}
.btn-warning>button{border-color:#f59e0b!important;color:#f59e0b!important;}
.btn-success>button{border-color:#10b981!important;color:#10b981!important;}

/* Metric */
[data-testid="stMetric"]{background:#0d1117;border:1px solid #1f2937;border-radius:8px;padding:12px 16px;}
[data-testid="stMetricLabel"]{color:#6b7280!important;font-size:10px!important;letter-spacing:1px!important;text-transform:uppercase;}
[data-testid="stMetricValue"]{color:#f1f5f9!important;font-size:20px!important;font-weight:600!important;}

/* Tabs */
.stTabs [data-baseweb="tab-list"]{background:#0d1117;border-bottom:1px solid #1f2937;gap:0;border-radius:8px 8px 0 0;}
.stTabs [data-baseweb="tab"]{background:transparent;border:none;border-bottom:2px solid transparent;color:#6b7280;font-size:11px;letter-spacing:1px;text-transform:uppercase;padding:10px 18px;border-radius:0;font-weight:500;}
.stTabs [aria-selected="true"]{background:transparent!important;border-bottom:2px solid #f59e0b!important;color:#f59e0b!important;}

/* Inputs */
.stTextInput>div>div>input{background:#111827!important;border:1px solid #1f2937!important;border-radius:6px!important;color:#f1f5f9!important;font-family:'JetBrains Mono',monospace!important;font-size:12px!important;}
.stSelectbox label,.stTextInput label,.stSlider label,.stFileUploader label{color:#94a3b8!important;font-size:11px!important;letter-spacing:.5px!important;}

/* Progress */
.stProgress>div>div>div{background:#f59e0b!important;border-radius:10px!important;}

/* Table */
.stDataFrame{border:1px solid #1f2937!important;border-radius:8px!important;}

/* Decision card */
.decision-card{border-radius:10px;padding:20px 22px;border:1px solid;}

/* Causal node (SVG override via plotly) */
.sensor-chip{display:inline-block;background:#111827;border:1px solid #1f2937;border-radius:4px;padding:3px 8px;font-size:10px;font-family:'JetBrains Mono',monospace;color:#94a3b8;margin:2px;}

/* Timeline */
.tl-item{display:flex;gap:12px;margin-bottom:12px;align-items:flex-start;}
.tl-dot{width:10px;height:10px;border-radius:50%;flex-shrink:0;margin-top:4px;}
.tl-line{width:1px;background:#1f2937;flex-shrink:0;margin-left:4px;}
.tl-content{flex:1;}
.tl-title{font-size:12px;font-weight:500;color:#f1f5f9;margin-bottom:2px;}
.tl-desc{font-size:11px;color:#6b7280;line-height:1.5;}
.tl-time{font-size:9px;color:#6b7280;font-family:'JetBrains Mono',monospace;margin-top:2px;}

/* Scrollable */
.scroll-box{max-height:300px;overflow-y:auto;padding-right:4px;}
.scroll-box::-webkit-scrollbar{width:3px;}
.scroll-box::-webkit-scrollbar-thumb{background:#374151;border-radius:10px;}

hr{border-color:#1f2937!important;margin:.75rem 0!important;}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────── PLOTLY THEME ───────────────────────────────────
PLOT_BASE = dict(
    paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
    font=dict(color=TEXT2, family="Inter, sans-serif", size=11),
    margin=dict(l=40, r=16, t=36, b=36),
    xaxis=dict(gridcolor="#1f2937", zerolinecolor="#1f2937",
               linecolor="#1f2937", tickfont=dict(size=10)),
    yaxis=dict(gridcolor="#1f2937", zerolinecolor="#1f2937",
               linecolor="#1f2937", tickfont=dict(size=10)),
)

def fig_theme(fig, height=220, title=""):
    fig.update_layout(**PLOT_BASE, height=height,
                      title=dict(text=title, font=dict(size=11, color=MUTED),
                                 x=0, xanchor="left") if title else None)
    return fig


# ─────────────────────────── SESSION STATE ──────────────────────────────────
def _init():
    defaults = dict(
        pipeline=None, simulator=None, alert_sys=None,
        running=False, sim_state=0, step=0,
        last_result=None, history=[], sensor_buf=[],
        maintenance_log=[], event_timeline=[],
        phone_number="", alert_enabled=True,
        last_alert_status=None, override_log=[],
        uploaded_df=None, use_upload=False,
        upload_ptr=0,
    )
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if st.session_state.pipeline is None:
        p = InferencePipeline()
        p.load()
        st.session_state.pipeline = p

    if st.session_state.simulator is None:
        st.session_state.simulator = SensorSimulator(seed=42)

    if st.session_state.alert_sys is None:
        st.session_state.alert_sys = AlertSystem()

_init()

pipeline  = st.session_state.pipeline
simulator = st.session_state.simulator
alert_sys = st.session_state.alert_sys


# ─────────────────────────── HELPERS ────────────────────────────────────────
def _now():
    return datetime.datetime.now().strftime("%H:%M:%S")

def _ts():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def severity_label(s):
    return ["HEALTHY","SLIGHT FAULT","MODERATE FAULT","SEVERE FAULT"][s]

def status_color(dom_state):
    return [GREEN, BLUE, AMBER, PURPLE, RED][dom_state]

def _push_event(title, desc, color):
    st.session_state.event_timeline.append(
        {"time": _ts(), "title": title, "desc": desc, "color": color}
    )
    if len(st.session_state.event_timeline) > 100:
        st.session_state.event_timeline = st.session_state.event_timeline[-100:]

def _empty_result():
    return {
        "severity_idx": 0,
        "severity_probs": [1.0, 0.0, 0.0, 0.0],
        "pred_set": [0],
        "uncertainty_label": "LOW",
        "belief": [1.0, 0.0, 0.0, 0.0, 0.0],
        "action_idx": 0,
        "action_name": ACTION_NAMES[0],
        "exp_cost_30d": 0.0,
        "all_action_costs": [0.0, 0.0, 0.0, 0.0, 0.0],
        "attribution": {name: 0.0 for name in SENSOR_NAMES},
        "dominant_state": 0,
        "dominant_state_name": STATE_NAMES[0],
    }


def _push_maintenance(result, override_action=None):
    if not result:
        return
    dom = int(result.get("dominant_state", 0))
    row = {
        "Timestamp":       _ts(),
        "Predicted Fault": STATE_NAMES[dom],
        "Severity":        severity_label(result["severity_idx"]),
        "Suggested Action":ACTION_NAMES[result["action_idx"]],
        "Override":        override_action or "—",
        "Uncertainty":     result["uncertainty_label"],
        "Critical P":      f"{result['belief'][4]:.1%}",
    }
    st.session_state.maintenance_log.insert(0, row)
    if len(st.session_state.maintenance_log) > 200:
        st.session_state.maintenance_log = st.session_state.maintenance_log[:200]

def step_sim():
    """Advance simulation by one window and return (window, result)."""
    if st.session_state.use_upload and st.session_state.uploaded_df is not None:
        df  = st.session_state.uploaded_df
        ptr = st.session_state.upload_ptr
        end = ptr + 100
        if end > len(df):
            ptr = 0; end = 100
            st.session_state.upload_ptr = 0
        chunk = df.iloc[ptr:end].values.astype(np.float32)
        st.session_state.upload_ptr = end
        window = chunk
    else:
        window = simulator.generate_window(100)

    result = pipeline.run(window)
    st.session_state.last_result = result
    st.session_state.step += 1

    # Buffer for graphs (keep 300 windows)
    st.session_state.sensor_buf.append(window.mean(axis=0).tolist())
    if len(st.session_state.sensor_buf) > 300:
        st.session_state.sensor_buf = st.session_state.sensor_buf[-300:]

    st.session_state.history.append(result)
    if len(st.session_state.history) > 300:
        st.session_state.history = st.session_state.history[-300:]

    # Auto log events
    dom = result["dominant_state"]
    if dom >= 3:
        _push_event("⚠ Critical State", f"Belief critical: {result['belief'][4]:.1%}", RED)
    elif dom == 2 and result["action_idx"] == 1:
        _push_event("📅 Maintenance Suggested", "Progressive degradation trend confirmed.", AMBER)

    # SMS alert
    if st.session_state.alert_enabled:
        phone = st.session_state.phone_number or None
        alert_status = alert_sys.check_and_alert(result, phone_override=phone)
        if alert_status.get("sent"):
            st.session_state.last_alert_status = alert_status

    return window, result


# Ensure we always have a result
if st.session_state.last_result is None:
    _window0, _res0 = step_sim()

result = st.session_state.last_result or _empty_result()
dom    = int(result["dominant_state"])
scol   = status_color(dom)
belief = np.array(result["belief"], dtype=float)


# ─────────────────────────── SIDEBAR ────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style="padding:16px 0 4px">
      <div style="font-size:18px;font-weight:700;color:#f1f5f9">⚙ HydraulicPDM</div>
      <div style="font-size:11px;color:#6b7280;margin-top:2px">Industrial Monitor v2.0</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    # Navigation
    page = st.selectbox("", [
        "🏠  Dashboard",
        "🧪  Instant Diagnosis",
        "📡  Live Monitor",
        "🧠  Causal Analysis",
        "🤖  Decision Engine",
        "📋  Maintenance Log",
        "🔔  Alert Settings",
        "⚙  Model Manager",
    ], label_visibility="collapsed")
    page_name = (page or "").strip()

    st.markdown("---")
    st.markdown('<div style="font-size:10px;color:#6b7280;letter-spacing:1px;text-transform:uppercase;margin-bottom:8px">SIMULATION</div>', unsafe_allow_html=True)

    sim_fault = st.selectbox("Inject Fault State", [
        "S0 — Healthy", "S1 — Early Degradation",
        "S2 — Progressive Degradation", "S3 — Sensor Anomaly", "S4 — Critical"
    ], label_visibility="visible")
    fault_token = sim_fault or "S0 — Healthy"
    simulator.set_state(int(fault_token[1]))

    c1, c2 = st.columns(2)
    with c1:
        if st.button("▶ START" if not st.session_state.running else "⏸ PAUSE",
                     use_container_width=True):
            st.session_state.running = not st.session_state.running
    with c2:
        if st.button("↺ RESET", use_container_width=True):
            pipeline.reset_belief()
            st.session_state.running    = False
            st.session_state.step       = 0
            st.session_state.history    = []
            st.session_state.sensor_buf = []
            st.session_state.event_timeline = []
            st.session_state.last_result = None
            st.rerun()

    st.markdown("---")
    # Upload
    st.markdown('<div style="font-size:10px;color:#6b7280;letter-spacing:1px;text-transform:uppercase;margin-bottom:8px">UPLOAD CSV DATA</div>', unsafe_allow_html=True)
    up = st.file_uploader("Upload sensor CSV", type=["csv"],
                           label_visibility="collapsed")
    if up:
        try:
            df_up = pd.read_csv(up)
            expected = ["PS1","PS2","PS3","PS4","PS5","PS6","FS1","VS1"]
            if all(c in df_up.columns for c in expected):
                st.session_state.uploaded_df  = df_up[expected]
                st.session_state.use_upload   = True
                st.session_state.upload_ptr   = 0
                st.success(f"Loaded {len(df_up)} rows")
            else:
                st.error("CSV must have columns: PS1–PS6, FS1, VS1")
        except Exception as e:
            st.error(f"Error: {e}")

    if st.session_state.use_upload:
        if st.button("🔄 Use Simulation Instead", use_container_width=True):
            st.session_state.use_upload = False

    st.markdown("---")
    st.markdown(f'<div style="font-size:10px;color:#6b7280">STEP: {st.session_state.step} &nbsp;|&nbsp; MODEL: {"✅ LOADED" if pipeline._loaded else "🟡 DEMO"}</div>', unsafe_allow_html=True)


# ─────────────────────────── ADVANCE SIM ────────────────────────────────────
if st.session_state.running:
    window, result = step_sim()
    result = result or _empty_result()
    dom    = int(result["dominant_state"])
    scol   = status_color(dom)
    belief = np.array(result["belief"], dtype=float)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════
if "Dashboard" in page_name:

    # ── TOP STATUS BAR ───────────────────────────────────────────────────
    unc_lbl  = result["uncertainty_label"]
    act_name = result["action_name"]
    risk_pct = int(belief[4]*100 + belief[2]*60 + belief[1]*20)
    risk_pct = min(risk_pct, 99)

    status_txt = ["NORMAL","EARLY FAULT","DEGRADING","SENSOR FAULT","CRITICAL FAILURE"][dom]
    st.markdown(f"""
    <div class="status-bar">
      <div style="display:flex;align-items:center;gap:10px">
        <div class="status-dot" style="background:{scol};box-shadow:0 0 8px {scol}"></div>
        <span class="status-label" style="color:{scol}">SYSTEM STATUS: {status_txt}</span>
        <span style="font-size:11px;color:#6b7280;margin-left:8px">Unit 001 · Pump Station A</span>
      </div>
      <div style="display:flex;align-items:center;gap:20px">
        <span style="font-size:11px;color:{AMBER}">Action: {act_name.upper()}</span>
        <span style="font-size:11px;color:#6b7280">Uncertainty: {unc_lbl}</span>
        <span class="status-time">🕐 {_ts()}</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── KPI CARDS ────────────────────────────────────────────────────────
    k1,k2,k3,k4,k5,k6 = st.columns(6)
    kpi_data = [
        (k1, "FAILURE PROB",  f"{belief[4]:.1%}", f"Critical state", RED    if belief[4]>0.3 else GREEN),
        (k2, "SEVERITY",      severity_label(result["severity_idx"]), f"Level {result['severity_idx']}/3", AMBER if result["severity_idx"]>1 else GREEN),
        (k3, "UNCERTAINTY",   unc_lbl,            f"Set size: {len(result['pred_set'])}", AMBER  if len(result["pred_set"])>1 else GREEN),
        (k4, "RISK SCORE",    f"{risk_pct}%",     "Combined risk index", RED if risk_pct>60 else (AMBER if risk_pct>30 else GREEN)),
        (k5, "HEALTH STATE",  STATE_NAMES[dom],   f"P={belief[dom]:.1%}", scol),
        (k6, "STEP COUNT",    str(st.session_state.step), "Windows processed", CYAN),
    ]
    for col, lbl, val, sub, color in kpi_data:
        with col:
            st.markdown(f"""
            <div class="kpi-card">
              <div class="kpi-accent" style="background:{color}"></div>
              <div class="kpi-label">{lbl}</div>
              <div class="kpi-value" style="color:{color}">{val}</div>
              <div class="kpi-sub">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── SENSOR GRAPHS ────────────────────────────────────────────────────
    st.markdown('<div class="sec-head"><span class="sec-title">📈 LIVE SENSOR READINGS</span><span class="sec-badge" style="background:#1f2937;color:#6b7280">REAL-TIME</span></div>', unsafe_allow_html=True)

    buf = st.session_state.sensor_buf
    if len(buf) >= 2:
        buf_arr = np.array(buf)
        t_ax    = list(range(len(buf_arr)))

        palette = [CYAN, AMBER, GREEN, RED, PURPLE, BLUE, "#f97316", "#ec4899"]
        fig_s   = make_subplots(rows=2, cols=4, shared_xaxes=True,
                                vertical_spacing=0.12, horizontal_spacing=0.06,
                                subplot_titles=SENSOR_NAMES)
        for idx in range(8):
            r, c = idx//4 + 1, idx%4 + 1
            y    = buf_arr[:, idx]
            nom  = NOMINAL_MEAN[idx]; std = NOMINAL_STD[idx]
            col_c = palette[idx]

            # Normal band
            fig_s.add_trace(go.Scatter(
                x=t_ax+t_ax[::-1],
                y=[nom+2*std]*len(t_ax)+[nom-2*std]*len(t_ax),
                fill='toself', fillcolor=_rgba(col_c, 0.08),
                line=dict(color="rgba(0,0,0,0)"), showlegend=False, hoverinfo='skip'
            ), row=r, col=c)
            # Signal
            fig_s.add_trace(go.Scatter(
                x=t_ax, y=y.tolist(), name=SENSOR_NAMES[idx],
                line=dict(color=col_c, width=1.5), showlegend=False,
                hovertemplate=f"{SENSOR_NAMES[idx]}: %{{y:.3f}}<extra></extra>"
            ), row=r, col=c)
            # Anomaly points
            anomaly_mask = np.abs(y - nom) > 2.5*std
            if anomaly_mask.any():
                ax = np.array(t_ax)[anomaly_mask]
                ay = y[anomaly_mask]
                fig_s.add_trace(go.Scatter(
                    x=ax.tolist(), y=ay.tolist(), mode='markers',
                    marker=dict(color=RED, size=6, symbol='x'),
                    showlegend=False, name="Anomaly",
                    hovertemplate=f"⚠ Anomaly: %{{y:.3f}}<extra></extra>"
                ), row=r, col=c)
            fig_s.update_yaxes(title_text=SENSOR_UNITS[idx], row=r, col=c,
                               gridcolor=BORDER, title_font=dict(size=9))
            fig_s.update_xaxes(gridcolor=BORDER, row=r, col=c)

        fig_s.update_layout(
            dict(PLOT_BASE), height=360,
            title=dict(text="", font=dict(size=11, color=MUTED)),
        )
        for i, nm in enumerate(SENSOR_NAMES):
            fig_s.update_annotations(
                patch=dict(font=dict(size=10, color=TEXT2)),
                selector=dict(text=nm)
            )
        st.plotly_chart(fig_s, use_container_width=True,
                        config={"displayModeBar": False})

    col_left, col_right = st.columns([5, 3])

    # ── BELIEF TRAJECTORY ────────────────────────────────────────────────
    with col_left:
        st.markdown('<div class="sec-head"><span class="sec-title">🩺 HEALTH STATE TRAJECTORY</span></div>', unsafe_allow_html=True)
        hist = st.session_state.history
        if len(hist) >= 2:
            fig_b = go.Figure()
            snames = ["Healthy","Early Deg.","Progressive","Sensor Anom.","Critical"]
            for i, (nm, sc) in enumerate(zip(snames, STATE_CSS)):
                fig_b.add_trace(go.Scatter(
                    x=list(range(len(hist))),
                    y=[h["belief"][i] for h in hist],
                    name=nm, stackgroup="one",
                    fillcolor=_rgba(sc, 0.45), line=dict(color=sc, width=1),
                    hovertemplate=f"{nm}: %{{y:.1%}}<extra></extra>"
                ))
            fig_b = fig_theme(fig_b, height=220, title="")
            fig_b.update_layout(
                yaxis=dict(range=[0,1], tickformat=".0%", gridcolor=BORDER),
                legend=dict(orientation="h", y=-0.3, font=dict(size=9)),
                hovermode="x unified",
            )
            st.plotly_chart(fig_b, use_container_width=True,
                            config={"displayModeBar": False})

    # ── DECISION PANEL (inline) ──────────────────────────────────────────
    with col_right:
        st.markdown('<div class="sec-head"><span class="sec-title">🤖 DECISION</span></div>', unsafe_allow_html=True)
        aidx   = result["action_idx"]
        acol   = ACTION_CSS[aidx]
        aicon  = ACTION_ICON[aidx]
        reason_map = [
            "System nominal. All sensors within expected range.",
            "Early degradation trend detected. Schedule maintenance proactively.",
            "Severe fault. High failure probability. Immediate action required.",
            "Sensor inconsistency detected. Physical fault unlikely — inspect hardware.",
            "High prediction uncertainty. Human expertise required.",
        ]
        top_attr = max(result["attribution"], key=result["attribution"].get, default="N/A")
        st.markdown(f"""
        <div class="decision-card" style="background:#0d1117;border-color:{acol}40;border-left:4px solid {acol}">
          <div style="font-size:10px;color:#6b7280;letter-spacing:1px;margin-bottom:8px;text-transform:uppercase">Recommended Action</div>
          <div style="font-size:22px;font-weight:700;color:{acol};margin-bottom:8px">{aicon} {ACTION_NAMES[aidx].upper()}</div>
          <div style="font-size:12px;color:#94a3b8;line-height:1.75;margin-bottom:12px">{reason_map[aidx]}</div>
          <div style="font-size:11px;line-height:1.9;color:#6b7280">
            <span style="color:#94a3b8">Root sensor:</span> {top_attr}<br>
            <span style="color:#94a3b8">Pred set:</span> {result["pred_set"]}<br>
            <span style="color:#94a3b8">30-day cost if ignored:</span> £{result["exp_cost_30d"]:,.0f}
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        # Belief bar
        fig_bl = go.Figure(go.Bar(
            x=belief, y=["Healthy","Early Deg.","Progressive","Sensor Anom.","Critical"],
            orientation="h", marker_color=STATE_CSS,
            text=[f"{b:.1%}" for b in belief], textposition="inside",
            textfont=dict(size=9), marker_line_width=0,
        ))
        fig_bl = fig_theme(fig_bl, height=180, title="")
        fig_bl.update_layout(xaxis=dict(range=[0,1], tickformat=".0%"),
                             yaxis=dict(gridcolor="rgba(0,0,0,0)"),
                             showlegend=False)
        st.plotly_chart(fig_bl, use_container_width=True,
                        config={"displayModeBar": False})

    # ── ALERT BANNER ─────────────────────────────────────────────────────
    if dom >= 3:
        st.markdown(f"""
        <div class="alert-card alert-critical" style="margin-top:8px">
          <div class="alert-title" style="color:{RED}">🔴 CRITICAL ALERT — {STATE_NAMES[dom].upper()}</div>
          <div class="alert-msg">Immediate attention required. Failure probability: {belief[4]:.1%}.
          Primary sensor: {max(result['attribution'], key=result['attribution'].get, default='N/A')}.
          {"SMS alert sent." if alert_sys.is_configured else "Configure SMS in Alert Settings."}</div>
          <div class="alert-time">{_ts()}</div>
        </div>
        """, unsafe_allow_html=True)
    elif dom == 2:
        st.markdown(f"""
        <div class="alert-card alert-warning" style="margin-top:8px">
          <div class="alert-title" style="color:{AMBER}">🟡 WARNING — Progressive Degradation</div>
          <div class="alert-msg">Progressive fault trend confirmed. Schedule maintenance soon to avoid failure.</div>
          <div class="alert-time">{_ts()}</div>
        </div>
        """, unsafe_allow_html=True)

    if st.session_state.running:
        time.sleep(1.5)
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════
# PAGE: INSTANT DIAGNOSIS (manual input → full detailed pipeline output)
# ═══════════════════════════════════════════════════════════════════════════
elif "Instant Diagnosis" in page_name:
    st.markdown('<div style="font-size:20px;font-weight:700;color:#f1f5f9;padding:8px 0 4px">🧪 INSTANT DIAGNOSIS</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:12px;color:{MUTED};padding:0 0 18px;max-width:760px;line-height:1.7">Enter a sensor reading manually — or start from a preset — and run it through the full detection → uncertainty → causal → decision pipeline. This uses its own belief state, so testing a hypothetical scenario here never disturbs the live belief trajectory on the Dashboard / Live Monitor pages.</div>', unsafe_allow_html=True)

    for i, nm in enumerate(SENSOR_NAMES):
        st.session_state.setdefault(f"manual_{nm}", float(NOMINAL_MEAN[i]))

    def _manual_window(readings: dict) -> np.ndarray:
        """Reuse the simulator's realistic waveform generator, centred on the
        manually-entered readings, without disturbing the live simulator's
        own fault-injection state (drift/state/clock are saved & restored)."""
        saved_drift = simulator._drift.copy()
        saved_state = simulator._state
        saved_t     = simulator._t
        simulator._drift = np.array(
            [readings[s] - NOMINAL_MEAN[i] for i, s in enumerate(SENSOR_NAMES)],
            dtype=np.float32)
        simulator._state = 0
        w = simulator.generate_window(100)
        simulator._drift, simulator._state, simulator._t = saved_drift, saved_state, saved_t
        return w

    left, right = st.columns([2, 1])

    with right:
        st.markdown('<div style="font-size:10px;color:#6b7280;letter-spacing:1px;text-transform:uppercase;margin-bottom:8px">QUICK PRESETS</div>', unsafe_allow_html=True)
        for s_idx, plabel in enumerate(["✅ Healthy", "🟡 Early Degradation",
                                         "🟠 Progressive Degradation",
                                         "🔷 Sensor Anomaly", "🔴 Critical"]):
            if st.button(plabel, use_container_width=True, key=f"preset_btn_{s_idx}"):
                drift = simulator._compute_drift(s_idx)
                for i, nm in enumerate(SENSOR_NAMES):
                    st.session_state[f"manual_{nm}"] = round(float(NOMINAL_MEAN[i] + drift[i]), 3)
                st.rerun()

        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        st.markdown('<div style="font-size:10px;color:#6b7280;letter-spacing:1px;text-transform:uppercase;margin-bottom:8px">OR COPY A READING</div>', unsafe_allow_html=True)
        if st.button("📥 From Live Monitor", use_container_width=True,
                     help="Copies the most recent simulated/uploaded reading into the fields"):
            if st.session_state.sensor_buf:
                last_row = np.array(st.session_state.sensor_buf)[-1]
                for i, nm in enumerate(SENSOR_NAMES):
                    st.session_state[f"manual_{nm}"] = round(float(last_row[i]), 3)
            st.rerun()
        if st.button("↺ Reset to Nominal", use_container_width=True):
            for i, nm in enumerate(SENSOR_NAMES):
                st.session_state[f"manual_{nm}"] = float(NOMINAL_MEAN[i])
            st.rerun()

    with left:
        st.markdown('<div style="font-size:10px;color:#6b7280;letter-spacing:1px;text-transform:uppercase;margin-bottom:8px">SENSOR READINGS</div>', unsafe_allow_html=True)
        input_cols = st.columns(4)
        for i, nm in enumerate(SENSOR_NAMES):
            with input_cols[i % 4]:
                st.number_input(
                    f"{nm}  ({SENSOR_UNITS[i]})", key=f"manual_{nm}",
                    min_value=0.0,
                    max_value=float(NOMINAL_MEAN[i] + 10 * NOMINAL_STD[i]),
                    step=max(round(NOMINAL_STD[i] / 10, 4), 0.001),
                    format="%.3f",
                    help=f"Nominal: {NOMINAL_MEAN[i]:.2f} ± {NOMINAL_STD[i]:.2f} {SENSOR_UNITS[i]}",
                )

        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        run_clicked = st.button("🔍  RUN DIAGNOSIS", use_container_width=True, type="primary")

    if run_clicked:
        readings = {nm: float(st.session_state[f"manual_{nm}"]) for nm in SENSOR_NAMES}
        manual_window = _manual_window(readings)
        with st.spinner("Running detection → RAPS → causal attribution → POMDP..."):
            st.session_state.manual_result   = pipeline.run_once(manual_window)
            st.session_state.manual_readings = readings

    # ── Detailed output ─────────────────────────────────────────────────────
    if st.session_state.get("manual_result"):
        mres  = st.session_state.manual_result
        mdom  = mres["dominant_state"]
        macol = status_color(mdom)
        maidx = mres["action_idx"]
        attr_sorted  = sorted(mres["attribution"].items(), key=lambda x: -x[1])
        top_sensors  = [k for k, _ in attr_sorted[:3]]

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        st.markdown(f"""
        <div style="background:#0d1117;border:1px solid {macol}40;border-left:4px solid {macol};border-radius:10px;padding:20px;margin-bottom:18px">
          <div style="font-size:10px;color:#6b7280;letter-spacing:1px;text-transform:uppercase;margin-bottom:8px">DIAGNOSIS RESULT</div>
          <div style="font-size:22px;font-weight:700;color:{macol}">{STATE_NAMES[mdom]} — {severity_label(mres['severity_idx'])}</div>
          <div style="font-size:13px;color:#94a3b8;margin-top:8px">Recommended action:
            <b style="color:{ACTION_CSS[maidx]}">{ACTION_ICON[maidx]} {ACTION_NAMES[maidx].upper()}</b>
            &nbsp;·&nbsp; Uncertainty: {mres['uncertainty_label']}
            &nbsp;·&nbsp; Prediction set: {{{', '.join(str(s) for s in mres['pred_set'])}}}
          </div>
        </div>
        """, unsafe_allow_html=True)

        k1, k2, k3, k4, k5 = st.columns(5)
        risk_pct = int(mres["belief"][4] * 100)
        for col, lbl, val, color in [
            (k1, "FAILURE PROB", f"{mres['belief'][4]:.1%}", RED if mres['belief'][4] > 0.3 else GREEN),
            (k2, "SEVERITY",     severity_label(mres["severity_idx"]), AMBER if mres["severity_idx"] > 1 else GREEN),
            (k3, "RISK SCORE",   f"{risk_pct}%", RED if risk_pct > 60 else (AMBER if risk_pct > 30 else GREEN)),
            (k4, "30-DAY COST",  f"£{mres['exp_cost_30d']:,.0f}", AMBER),
            (k5, "TOP SENSOR",   top_sensors[0] if top_sensors else "N/A", CYAN),
        ]:
            with col:
                st.markdown(f"""
                <div class="kpi-card">
                  <div class="kpi-accent" style="background:{color}"></div>
                  <div class="kpi-label">{lbl}</div>
                  <div class="kpi-value" style="color:{color};font-size:19px">{val}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        d1, d2 = st.columns(2)
        with d1:
            fig_sp = go.Figure(go.Bar(
                x=["Sev 0\n(Healthy)", "Sev 1\n(Slight)", "Sev 2\n(Moderate)", "Sev 3\n(Severe)"],
                y=mres["severity_probs"], marker_color=[GREEN, BLUE, AMBER, RED], marker_line_width=0,
                text=[f"{p:.1%}" for p in mres["severity_probs"]], textposition="outside",
                textfont=dict(size=10, color=TEXT),
            ))
            fig_sp = fig_theme(fig_sp, height=210, title="Severity probability distribution")
            fig_sp.update_layout(yaxis=dict(range=[0, 1.15], tickformat=".0%"), showlegend=False)
            st.plotly_chart(fig_sp, use_container_width=True, config={"displayModeBar": False})

            fig_bl = go.Figure(go.Bar(
                x=STATE_NAMES, y=mres["belief"], marker_color=STATE_CSS, marker_line_width=0,
                text=[f"{b:.1%}" for b in mres["belief"]], textposition="outside",
                textfont=dict(size=10, color=TEXT),
            ))
            fig_bl = fig_theme(fig_bl, height=210, title="Belief distribution over health states")
            fig_bl.update_layout(yaxis=dict(range=[0, 1.15], tickformat=".0%"), showlegend=False)
            st.plotly_chart(fig_bl, use_container_width=True, config={"displayModeBar": False})

        with d2:
            fig_at = go.Figure(go.Bar(
                x=[v for _, v in attr_sorted], y=[k for k, _ in attr_sorted], orientation="h",
                marker_color=[RED if v > 0.6 else (AMBER if v > 0.3 else GREEN) for _, v in attr_sorted],
                marker_line_width=0, text=[f"{v:.3f}" for _, v in attr_sorted], textposition="outside",
                textfont=dict(size=10, color=TEXT),
            ))
            fig_at = fig_theme(fig_at, height=210, title="Causal attribution per sensor")
            fig_at.update_layout(xaxis=dict(range=[0, 1.1]), yaxis=dict(gridcolor="rgba(0,0,0,0)"), showlegend=False)
            st.plotly_chart(fig_at, use_container_width=True, config={"displayModeBar": False})

            fig_ac = go.Figure(go.Bar(
                x=ACTION_NAMES, y=mres["all_action_costs"],
                marker_color=[ACTION_CSS[maidx] if i == maidx else BORDER for i in range(5)],
                marker_line_width=0, text=[f"£{c:,.0f}" for c in mres["all_action_costs"]], textposition="outside",
                textfont=dict(size=10, color=TEXT),
            ))
            fig_ac = fig_theme(fig_ac, height=210, title="Expected cost per action")
            st.plotly_chart(fig_ac, use_container_width=True, config={"displayModeBar": False})

        # Written narrative — ties every number above into plain English
        uncertainty_txt = (
            f"though conformal calibration reports <b style='color:{AMBER}'>{mres['uncertainty_label'].lower()}</b> "
            f"uncertainty (plausible severities: {', '.join(str(s) for s in mres['pred_set'])})"
            if len(mres["pred_set"]) > 1 else
            f"with <b style='color:{GREEN}'>high confidence</b> (a single plausible severity class)"
        )
        narrative = (
            f"The entered readings correspond to a <b style='color:{macol}'>{STATE_NAMES[mdom].lower()}</b> state "
            f"with {mres['belief'][mdom]:.0%} belief confidence. The model places this window in the "
            f"<b>{severity_label(mres['severity_idx']).lower()}</b> severity class, {uncertainty_txt}. "
            f"The sensors contributing most to this diagnosis are <b style='color:{CYAN}'>{', '.join(top_sensors)}</b>. "
            f"Given the current belief, the POMDP decision engine recommends "
            f"<b style='color:{ACTION_CSS[maidx]}'>{ACTION_NAMES[maidx]}</b> — the expected 30-day cost under "
            f"this policy is <b>£{mres['exp_cost_30d']:,.0f}</b>, versus "
            f"£{max(mres['all_action_costs']):,.0f} for the worst available action."
        )
        st.markdown(f"""
        <div style="background:#0d1117;border:1px solid #1f2937;border-radius:10px;padding:18px;margin-top:4px">
          <div style="font-size:10px;color:#6b7280;letter-spacing:1px;text-transform:uppercase;margin-bottom:10px">DETAILED NARRATIVE</div>
          <div style="font-size:13px;color:#cbd5e1;line-height:1.9">{narrative}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        ac1, ac2, ac3 = st.columns(3)
        with ac1:
            if st.button("📋 Add to Maintenance Log", use_container_width=True):
                _push_maintenance(mres)
                st.success("Logged to Maintenance Log")
        with ac2:
            report = {**mres, "input_readings": st.session_state.manual_readings, "generated_at": _ts()}
            st.download_button(
                "⬇ Download Full Report (JSON)",
                data=json.dumps(report, indent=2),
                file_name=f"diagnosis_{_ts().replace(' ', '_').replace(':', '-')}.json",
                mime="application/json", use_container_width=True,
            )
        with ac3:
            if st.button("🔔 Check Alert Conditions", use_container_width=True,
                         help="Runs this result through the same threshold/cooldown logic as live monitoring"):
                r = alert_sys.check_and_alert(mres)
                if r["sent"]:
                    st.success(f"SMS sent — {r['reason']}")
                else:
                    st.info(f"Not sent — {r['reason']}")


# ═══════════════════════════════════════════════════════════════════════════
# PAGE: LIVE MONITOR
# ═══════════════════════════════════════════════════════════════════════════
elif "Live Monitor" in page_name:
    st.markdown('<div style="font-size:20px;font-weight:700;color:#f1f5f9;padding:8px 0 16px">📡 LIVE SENSOR MONITOR</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["SENSOR WAVEFORMS", "FREQUENCY (CWT)", "SEVERITY ESTIMATE", "GAUGE VIEW"])

    with tab1:
        sel = st.multiselect("Sensors", list(range(8)),
                             format_func=lambda i: SENSOR_NAMES[i], default=[0,6,7])
        buf_arr = np.array(st.session_state.sensor_buf) if len(st.session_state.sensor_buf)>1 else np.zeros((2,8))
        if sel:
            pal = [CYAN,AMBER,GREEN,RED,PURPLE,BLUE,"#f97316","#ec4899"]
            rows = len(sel)
            fig_w = make_subplots(rows=rows, cols=1, shared_xaxes=True,
                                  vertical_spacing=0.04)
            for ri, idx in enumerate(sel, 1):
                y   = buf_arr[:, idx]
                nom = NOMINAL_MEAN[idx]; std = NOMINAL_STD[idx]
                t_w = list(range(len(y)))
                fig_w.add_trace(go.Scatter(
                    x=t_w+t_w[::-1],
                    y=[nom+2*std]*len(t_w)+[nom-2*std]*len(t_w),
                    fill='toself', fillcolor=_rgba(pal[idx], 0.08),
                    line=dict(color="rgba(0,0,0,0)"), showlegend=False, hoverinfo='skip'
                ), row=ri, col=1)
                fig_w.add_trace(go.Scatter(
                    x=t_w, y=y.tolist(),
                    line=dict(color=pal[idx], width=1.8),
                    name=SENSOR_NAMES[idx], showlegend=False,
                    hovertemplate=f"{SENSOR_NAMES[idx]}: %{{y:.3f}} {SENSOR_UNITS[idx]}<extra></extra>"
                ), row=ri, col=1)
                anomaly_m = np.abs(y - nom) > 2.5*std
                if anomaly_m.any():
                    fig_w.add_trace(go.Scatter(
                        x=np.array(t_w)[anomaly_m].tolist(),
                        y=y[anomaly_m].tolist(), mode='markers',
                        marker=dict(color=RED, size=7, symbol='x'),
                        name="Anomaly", showlegend=False,
                        hovertemplate="⚠ Anomaly: %{y:.3f}<extra></extra>"
                    ), row=ri, col=1)
                fig_w.update_yaxes(title_text=f"{SENSOR_NAMES[idx]} ({SENSOR_UNITS[idx]})",
                                   row=ri, col=1, gridcolor=BORDER, title_font=dict(size=9))
                fig_w.update_xaxes(gridcolor=BORDER, row=ri, col=1)
            fig_w.update_layout(dict(PLOT_BASE), height=90+100*rows,
                                title=dict(text="Sensor waveform with anomaly overlay",
                                           font=dict(size=10,color=MUTED)))
            st.plotly_chart(fig_w, use_container_width=True,
                            config={"displayModeBar": True})

    with tab2:
        from core.preprocessing import compute_cwt_scalogram
        latest_win = simulator.generate_window(100)
        scalo = compute_cwt_scalogram(latest_win[:, 7], n_scales=32)
        fig_cwt = go.Figure(go.Heatmap(
            z=scalo, colorscale="Viridis", showscale=True,
            colorbar=dict(tickfont=dict(size=9, color=TEXT2), len=0.8),
            hovertemplate="Scale %{y}, t=%{x}: %{z:.3f}<extra></extra>",
        ))
        fig_cwt = fig_theme(fig_cwt, height=260, title="CWT Scalogram — VS1 Vibration Channel (Morlet wavelet)")
        st.plotly_chart(fig_cwt, use_container_width=True, config={"displayModeBar": False})
        st.markdown('<div style="font-size:11px;color:#6b7280;line-height:1.8;padding:10px 0">Bright horizontal bands = sustained fault frequencies. Vertical streaks = transient impact events (cavitation, bearing strikes). Bearing fault frequencies appear as periodic diagonal patterns shifting with load.</div>', unsafe_allow_html=True)

    with tab3:
        c1, c2 = st.columns([3,2])
        with c1:
            probs = result["severity_probs"]
            pset  = result["pred_set"]
            fig_sv = go.Figure(go.Bar(
                x=["Sev 0\n(Healthy)","Sev 1\n(Slight)","Sev 2\n(Moderate)","Sev 3\n(Severe)"],
                y=probs,
                marker_color=[GREEN if i in pset else BORDER for i in range(4)],
                marker_line_color=[GREEN if i in pset else CARD for i in range(4)],
                marker_line_width=2,
                text=[f"{p:.1%}" for p in probs], textposition="outside",
                textfont=dict(size=10, color=TEXT),
            ))
            fig_sv = fig_theme(fig_sv, height=240,
                               title="Severity probability distribution (RAPS set highlighted in green)")
            fig_sv.update_layout(yaxis=dict(range=[0,1.1], tickformat=".0%"), showlegend=False)
            st.plotly_chart(fig_sv, use_container_width=True, config={"displayModeBar":False})

        with c2:
            st.markdown(f"""
            <div style="background:#0d1117;border:1px solid #1f2937;border-radius:10px;padding:16px;margin-top:4px">
              <div style="font-size:10px;color:#6b7280;letter-spacing:1px;margin-bottom:10px;text-transform:uppercase">RAPS Prediction Set</div>
              <div style="font-size:28px;font-weight:700;color:{AMBER};margin-bottom:6px">{set(result["pred_set"])}</div>
              <div style="font-size:11px;color:#94a3b8;margin-bottom:6px">Coverage guarantee ≥ 90%</div>
              <div style="font-size:10px;color:#6b7280">Set size: {len(result["pred_set"])} &nbsp;|&nbsp; {result["uncertainty_label"]}</div>
            </div>
            """, unsafe_allow_html=True)

            if len(st.session_state.history) > 2:
                ss = [len(h["pred_set"]) for h in st.session_state.history[-100:]]
                fig_ss = go.Figure(go.Scatter(y=ss, fill="tozeroy",
                    fillcolor=_rgba(AMBER, 0.13), line=dict(color=AMBER, width=1.5)))
                fig_ss = fig_theme(fig_ss, height=130, title="Prediction set size history")
                fig_ss.update_layout(yaxis=dict(range=[0,5]), showlegend=False)
                st.plotly_chart(fig_ss, use_container_width=True, config={"displayModeBar":False})

    with tab4:
        latest_w = simulator.generate_window(100)
        g_cols   = st.columns(4)
        for idx in range(8):
            with g_cols[idx % 4]:
                val = float(latest_w[:, idx].mean())
                nom = NOMINAL_MEAN[idx]; std = NOMINAL_STD[idx]
                z   = abs(val - nom) / (std + 1e-8)
                color = GREEN if z < 1.5 else (AMBER if z < 2.5 else RED)
                fig_g = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=round(val, 2),
                    delta={"reference": nom, "valueformat": ".2f"},
                    number={"suffix": f" {SENSOR_UNITS[idx]}", "font": {"size":16,"color":color}},
                    title={"text": SENSOR_NAMES[idx], "font": {"size":11,"color":MUTED}},
                    gauge={
                        "axis": {"range":[0, nom*2], "tickcolor":MUTED, "tickfont":{"size":8}},
                        "bar":  {"color": color, "thickness":0.22},
                        "bgcolor": BORDER,
                        "borderwidth": 0,
                        "steps":[
                            {"range":[0, nom*0.85], "color":"#0a0f1a"},
                            {"range":[nom*0.85,nom*1.15], "color":"#0f1a14"},
                            {"range":[nom*1.15,nom*2],   "color":"#1a0a0a"},
                        ],
                        "threshold":{"line":{"color":AMBER,"width":2},"value":nom},
                    }
                ))
                fig_g.update_layout(paper_bgcolor=CARD, plot_bgcolor=CARD,
                                    height=155, margin=dict(l=8,r=8,t=28,b=8),
                                    font=dict(color=TEXT, size=9))
                st.plotly_chart(fig_g, use_container_width=True, config={"displayModeBar":False})

    if st.session_state.running:
        time.sleep(1.5); st.rerun()


# ═══════════════════════════════════════════════════════════════════════════
# PAGE: CAUSAL ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════
elif "Causal" in page_name:
    st.markdown('<div style="font-size:20px;font-weight:700;color:#f1f5f9;padding:8px 0 16px">🧠 CAUSAL FAULT ATTRIBUTION</div>', unsafe_allow_html=True)

    c1, c2 = st.columns([3,2])
    attr   = result["attribution"]
    graph_edges, graph_method = pipeline.causal_edges()
    is_trained_graph = graph_method in ("RHINO", "VAR")

    with c1:
        # Attribution bar
        names  = list(attr.keys())
        vals   = list(attr.values())
        pairs  = sorted(zip(vals, names), reverse=True)
        vals_s, names_s = zip(*pairs)
        colors = [RED if v>0.6 else (AMBER if v>0.3 else GREEN) for v in vals_s]
        fig_at = go.Figure(go.Bar(
            x=list(vals_s), y=list(names_s), orientation="h",
            marker_color=colors, marker_line_width=0,
            text=[f"{v:.3f}" for v in vals_s], textposition="outside",
            textfont=dict(size=10, color=TEXT),
            hovertemplate="%{y}: %{x:.3f} attribution score<extra></extra>",
        ))
        fig_at = fig_theme(fig_at, height=240,
                           title="Causal Attribution — Counterfactual contribution per sensor")
        fig_at.update_layout(xaxis=dict(range=[0,1.1]),
                             yaxis=dict(gridcolor="rgba(0,0,0,0)"), showlegend=False)
        st.plotly_chart(fig_at, use_container_width=True, config={"displayModeBar":False})

        # Causal graph (node-link via plotly) — real 8 sensors always;
        # edges come from the trained RHINO/VAR graph when available,
        # otherwise a physically-plausible default skeleton.
        badge_col = GREEN if is_trained_graph else MUTED
        st.markdown(f"""<div class="sec-head" style="margin-top:4px">
            <span class="sec-title">CAUSAL GRAPH</span>
            <span class="sec-badge" style="background:{badge_col}22;color:{badge_col}">{graph_method}</span>
        </div>""", unsafe_allow_html=True)
        nodes = SENSOR_NAMES  # PS1-PS6, FS1, VS1 — the real 8 sensors, always

        import math
        n = len(nodes)
        angles  = [2*math.pi*i/n - math.pi/2 for i in range(n)]
        nx = [0.85*math.cos(a)+1 for a in angles]
        ny = [0.85*math.sin(a)+1 for a in angles]
        pos = {nm:(nx[i],ny[i]) for i,nm in enumerate(nodes)}

        top_sensor = names_s[0] if names_s else ""
        edge_traces = []
        for e in graph_edges:
            src, dst, lag = e["cause"], e["effect"], e["lag"]
            if src not in pos or dst not in pos:
                continue
            w = float(e.get("weight", 0.3))
            x0,y0 = pos[src]; x1,y1 = pos[dst]
            mx,my = (x0+x1)/2, (y0+y1)/2
            is_active = (src == top_sensor or dst == top_sensor)
            ecol = RED if is_active else BORDER
            edge_traces.append(go.Scatter(
                x=[x0,x1,None], y=[y0,y1,None],
                mode="lines", line=dict(color=ecol, width=(1+3*w) if is_active else (0.5+1.5*w)),
                showlegend=False, hoverinfo="skip",
            ))
            edge_traces.append(go.Scatter(
                x=[mx], y=[my], mode="text",
                text=[f"lag {lag}"], textfont=dict(size=8, color=AMBER if is_active else MUTED),
                showlegend=False, hoverinfo="skip",
            ))

        node_colors = []
        for nm in nodes:
            v = attr.get(nm, 0)
            node_colors.append(RED if v>0.6 else (AMBER if v>0.3 else CYAN))

        node_trace = go.Scatter(
            x=nx, y=ny, mode="markers+text",
            text=nodes, textposition="top center",
            textfont=dict(size=11, color=TEXT),
            marker=dict(size=22, color=node_colors,
                        line=dict(color=BORDER, width=1.5)),
            hovertemplate="%{text}: attribution score " +
                          "<br>%{customdata:.3f}<extra></extra>",
            customdata=[attr.get(nm,0) for nm in nodes],
            showlegend=False,
        )
        fig_cg = go.Figure(data=edge_traces + [node_trace])
        fig_cg.update_layout(
            paper_bgcolor=PLOT_BASE["paper_bgcolor"], plot_bgcolor=PLOT_BASE["plot_bgcolor"],
            font=PLOT_BASE["font"], margin=PLOT_BASE["margin"], height=300,
            title=dict(text="Node = sensor, Edge = causal link, Lag = time delay in cycles",
                       font=dict(size=10, color=MUTED)),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.3,2.3]),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.3,2.3]),
        )
        st.plotly_chart(fig_cg, use_container_width=True, config={"displayModeBar":False})
        if not is_trained_graph:
            st.markdown(f'<div style="font-size:10px;color:{MUTED};padding:2px 0 0">Showing the default engineering skeleton — train Kaggle Notebook 2 and upload <code>rhino_graph.pkl</code> in Model Manager for the learned graph.</div>', unsafe_allow_html=True)

    with c2:
        top_s = names_s[0] if names_s else "N/A"
        dom_s = result["dominant_state"]

        # Build an actual 2-hop causal path from the real graph, starting
        # at the top-attributed sensor, instead of a hardcoded chain.
        by_cause = {}
        for e in graph_edges:
            by_cause.setdefault(e["cause"], []).append(e)
        path_hops = []
        cur, visited = top_s, {top_s}
        for _ in range(3):
            outs = [e for e in by_cause.get(cur, []) if e["effect"] not in visited]
            if not outs:
                break
            nxt = max(outs, key=lambda e: e.get("weight", 0))
            path_hops.append(nxt)
            visited.add(nxt["effect"])
            cur = nxt["effect"]

        path_map = [
            "No significant causal chain. System operating normally.",
            f"{top_s} shows early anomaly → downstream sensors starting to respond.",
            f"{top_s} anomaly propagating through {len(path_hops)} learned causal link(s) below.",
            f"{top_s} reading inconsistent with physical neighbours. Sensor hardware fault likely.",
            f"Full causal chain active from {top_s}. Cascade failure imminent — see path below.",
        ]
        st.markdown(f"""
        <div style="background:#0d1117;border:1px solid #1f2937;border-radius:10px;padding:16px;margin-bottom:12px">
          <div style="font-size:10px;color:#6b7280;letter-spacing:1px;margin-bottom:10px;text-transform:uppercase">ROOT CAUSE EXPLANATION</div>
          <div style="font-size:14px;font-weight:600;color:#f1f5f9;margin-bottom:8px">{STATE_NAMES[dom_s]}</div>
          <div style="font-size:12px;color:#94a3b8;line-height:1.8;margin-bottom:12px">{path_map[dom_s]}</div>
          <div style="border-top:1px solid #1f2937;padding-top:10px">
            <div style="font-size:10px;color:#6b7280;margin-bottom:6px;text-transform:uppercase;letter-spacing:1px">Top Sensors</div>
            {"".join(f'<span class="sensor-chip" style="color:{RED if attr.get(nm,0)>0.6 else (AMBER if attr.get(nm,0)>0.3 else TEXT2)}">{nm}: {attr.get(nm,0):.3f}</span>' for nm in list(names_s)[:5])}
          </div>
        </div>

        <div style="background:#0d1117;border:1px solid #1f2937;border-radius:10px;padding:16px">
          <div style="font-size:10px;color:#6b7280;letter-spacing:1px;margin-bottom:10px;text-transform:uppercase">CAUSAL PATH (ACTIVE)</div>
          <div style="font-size:12px;color:#94a3b8;line-height:2.2;font-family:'JetBrains Mono',monospace">
            {(f'<b style="color:#f1f5f9">{top_s}</b>' + "".join(f' <span style="color:#f59e0b">→</span> {h["effect"]} &nbsp;<span style="color:#6b7280">[lag {h["lag"]}]</span>' for h in path_hops)) if path_hops else f'{top_s} — no downstream causal links found in the current graph.'}
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Attribution detail table
        df_a = pd.DataFrame([
            {"Sensor": nm, "Score": f"{v:.3f}",
             "Status": "PRIMARY" if v>0.6 else ("SECONDARY" if v>0.3 else "NORMAL"),
             "Z-approx": f"{v*4:.1f}σ"}
            for nm, v in sorted(attr.items(), key=lambda x: -x[1])
        ])
        st.dataframe(df_a, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE: DECISION ENGINE
# ═══════════════════════════════════════════════════════════════════════════
elif "Decision" in page_name:
    st.markdown('<div style="font-size:20px;font-weight:700;color:#f1f5f9;padding:8px 0 16px">🤖 POMDP DECISION ENGINE</div>', unsafe_allow_html=True)

    aidx  = result["action_idx"]
    acol  = ACTION_CSS[aidx]
    aicon = ACTION_ICON[aidx]
    costs = result["all_action_costs"]
    dom   = result["dominant_state"]

    reason_full = [
        f"System operating normally (P(Healthy)={belief[0]:.1%}). All sensors within tolerance. No action needed — continuing operation is cost-optimal.",
        f"Progressive degradation trend detected (P(Progressive)={belief[2]:.1%}). Scheduling maintenance now costs £1,200 and prevents an expected £{costs[0]:,.0f} in failure cost.",
        f"Critical state probability {belief[4]:.1%} exceeds safe threshold. Immediate shutdown required to prevent catastrophic failure and safety incident.",
        f"Sensor inconsistency pattern detected (P(SensorAnomaly)={belief[3]:.1%}). Physical fault is unlikely — sensor hardware inspection is the appropriate action.",
        f"Prediction uncertainty is high (set size {len(result['pred_set'])}). Model confidence insufficient for automated decision. Escalating to human operator.",
    ]
    st.markdown(f"""
    <div style="background:#0d1117;border:1px solid {acol}40;border-left:4px solid {acol};border-radius:10px;padding:22px;margin-bottom:20px">
      <div style="font-size:10px;color:#6b7280;letter-spacing:1px;text-transform:uppercase;margin-bottom:10px">POMDP OPTIMAL ACTION · CVaR₀.₁ Objective</div>
      <div style="font-size:26px;font-weight:700;color:{acol};margin-bottom:10px">{aicon} {ACTION_NAMES[aidx].upper()}</div>
      <div style="font-size:13px;color:#94a3b8;line-height:1.8;max-width:700px">{reason_full[aidx]}</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns([3,2])
    with c1:
        fig_ac = go.Figure(go.Bar(
            x=ACTION_NAMES, y=costs,
            marker_color=[acol if i==aidx else BORDER for i in range(5)],
            marker_line_width=0,
            text=[f"£{c:,.0f}" for c in costs], textposition="outside",
            textfont=dict(size=10, color=TEXT),
        ))
        fig_ac = fig_theme(fig_ac, height=240, title="Expected cost per action given current belief state")
        fig_ac.update_layout(yaxis=dict(title="Expected cost (£)"), showlegend=False)
        st.plotly_chart(fig_ac, use_container_width=True, config={"displayModeBar":False})

        # Belief state bar
        fig_bl2 = go.Figure(go.Bar(
            x=STATE_NAMES, y=belief,
            marker_color=STATE_CSS, marker_line_width=0,
            text=[f"{b:.1%}" for b in belief], textposition="outside",
            textfont=dict(size=10, color=TEXT),
        ))
        fig_bl2 = fig_theme(fig_bl2, height=200, title="Current belief distribution over health states")
        fig_bl2.update_layout(yaxis=dict(range=[0,1.1], tickformat=".0%"), showlegend=False)
        st.plotly_chart(fig_bl2, use_container_width=True, config={"displayModeBar":False})

    with c2:
        st.markdown(f"""
        <div style="background:#0d1117;border:1px solid #1f2937;border-radius:10px;padding:16px;margin-bottom:12px">
          <div style="font-size:10px;color:#6b7280;letter-spacing:1px;text-transform:uppercase;margin-bottom:8px">30-DAY COST PROJECTION</div>
          <div style="font-size:28px;font-weight:700;color:{AMBER}">£{result["exp_cost_30d"]:,.0f}</div>
          <div style="font-size:11px;color:#6b7280;margin-top:4px">If recommended action taken</div>
        </div>
        <div style="background:#0d1117;border:1px solid #1f2937;border-radius:10px;padding:16px;margin-bottom:12px">
          <div style="font-size:10px;color:#6b7280;letter-spacing:1px;text-transform:uppercase;margin-bottom:8px">RISK OBJECTIVE</div>
          <div style="font-size:12px;color:#94a3b8;line-height:1.8">
            Policy uses <b style="color:{AMBER}">CVaR₀.₁</b> — optimises the worst 10% of cost outcomes rather than the mean. Appropriate for safety-critical systems.
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Override section
        st.markdown('<div style="font-size:10px;color:#6b7280;letter-spacing:1px;text-transform:uppercase;margin-bottom:8px">OPERATOR OVERRIDE</div>', unsafe_allow_html=True)
        ov_action = st.selectbox("Override action", ACTION_NAMES, index=aidx, label_visibility="collapsed") or ACTION_NAMES[aidx]
        ov_reason = st.text_input("Reason", placeholder="Enter reason for override...", label_visibility="collapsed")
        if st.button("✅ SUBMIT OVERRIDE", use_container_width=True):
            if ov_reason:
                new_idx = ACTION_NAMES.index(ov_action)
                pipeline.last_action = new_idx
                override_row = {
                    "time": _ts(), "original": ACTION_NAMES[aidx],
                    "override": ov_action, "reason": ov_reason,
                }
                st.session_state.override_log.insert(0, override_row)
                _push_event("👤 Override", f"{ACTION_NAMES[aidx]} → {ov_action}: {ov_reason}", PURPLE)
                _push_maintenance(result, override_action=ov_action)
                st.success(f"Override logged: {ov_action}")
            else:
                st.error("Please enter a reason.")

        if st.session_state.override_log:
            st.markdown('<div style="font-size:10px;color:#6b7280;margin-top:12px;margin-bottom:6px;text-transform:uppercase;letter-spacing:1px">Override History</div>', unsafe_allow_html=True)
            for ov in st.session_state.override_log[:5]:
                st.markdown(f'<div style="font-size:10px;color:#6b7280;font-family:\'JetBrains Mono\',monospace;padding:3px 0">{ov["time"][-8:]}: {ov["original"]}→{ov["override"]}</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE: MAINTENANCE LOG
# ═══════════════════════════════════════════════════════════════════════════
elif "Maintenance" in page_name:
    st.markdown('<div style="font-size:20px;font-weight:700;color:#f1f5f9;padding:8px 0 16px">📋 MAINTENANCE LOG & EVENT TIMELINE</div>', unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["MAINTENANCE LOG", "EVENT TIMELINE"])

    with tab1:
        c1, c2 = st.columns([2,1])
        with c1:
            if st.button("📋 Log Current State", use_container_width=True):
                _push_maintenance(result)
                st.success("Logged.")
        with c2:
            if st.session_state.maintenance_log:
                df_ml = pd.DataFrame(st.session_state.maintenance_log)
                csv   = df_ml.to_csv(index=False).encode()
                st.download_button("⬇ Export CSV", data=csv,
                                   file_name="maintenance_log.csv", mime="text/csv",
                                   use_container_width=True)

        if st.session_state.maintenance_log:
            st.dataframe(pd.DataFrame(st.session_state.maintenance_log),
                         use_container_width=True, hide_index=True)
        else:
            st.markdown('<div style="color:#6b7280;font-size:13px;padding:20px 0">No log entries yet. Click "Log Current State" or let the system run.</div>', unsafe_allow_html=True)

    with tab2:
        if st.button("🗑 Clear Timeline", use_container_width=False):
            st.session_state.event_timeline = []

        tl = list(reversed(st.session_state.event_timeline[-50:]))
        if tl:
            st.markdown('<div class="scroll-box">', unsafe_allow_html=True)
            for ev in tl:
                st.markdown(f"""
                <div class="tl-item">
                  <div class="tl-dot" style="background:{ev['color']}"></div>
                  <div class="tl-content">
                    <div class="tl-title">{ev["title"]}</div>
                    <div class="tl-desc">{ev["desc"]}</div>
                    <div class="tl-time">{ev["time"]}</div>
                  </div>
                </div>
                """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div style="color:#6b7280;font-size:13px;padding:20px 0">No events yet. Start the simulation to generate events.</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE: ALERT SETTINGS
# ═══════════════════════════════════════════════════════════════════════════
elif "Alert" in page_name:
    st.markdown('<div style="font-size:20px;font-weight:700;color:#f1f5f9;padding:8px 0 16px">🔔 ALERT SETTINGS & SMS NOTIFICATIONS</div>', unsafe_allow_html=True)

    status = alert_sys.get_status()
    col1, col2 = st.columns([3,2])

    with col1:
        configured_color = GREEN if status["configured"] else AMBER
        st.markdown(f"""
        <div style="background:#0d1117;border:1px solid #1f2937;border-radius:10px;padding:18px;margin-bottom:16px">
          <div style="font-size:10px;color:#6b7280;letter-spacing:1px;text-transform:uppercase;margin-bottom:10px">TWILIO SMS STATUS</div>
          <div style="font-size:14px;font-weight:600;color:{configured_color};margin-bottom:6px">
            {"✅ Configured & Ready" if status["configured"] else "🟡 Not Configured — Demo Mode"}
          </div>
          <div style="font-size:12px;color:#6b7280;line-height:1.8">
            From: {status["from"]}<br>
            To: {status["to"]}<br>
            Alerts sent: {status["alerts_sent"]}<br>
            Total checks: {status["total_checked"]}
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div style="font-size:13px;font-weight:600;color:#f1f5f9;margin-bottom:10px">Setup Instructions</div>', unsafe_allow_html=True)
        st.markdown("""
        <div style="background:#0d1117;border:1px solid #1f2937;border-radius:8px;padding:14px;font-size:12px;color:#94a3b8;line-height:2.0">
          <b style="color:#f1f5f9">Step 1:</b> Go to <a href="https://www.twilio.com/try-twilio" target="_blank" style="color:#3b82f6">twilio.com/try-twilio</a> — free trial, no credit card<br>
          <b style="color:#f1f5f9">Step 2:</b> Get your Account SID, Auth Token, and a Twilio phone number<br>
          <b style="color:#f1f5f9">Step 3:</b> Edit <code style="color:#f59e0b">.streamlit/secrets.toml</code> in your project:<br>
          <pre style="background:#111827;padding:10px;border-radius:6px;margin:6px 0;font-size:11px;color:#10b981">TWILIO_ACCOUNT_SID = "ACxxxxxxxxxxxxxxx"
TWILIO_AUTH_TOKEN  = "your_auth_token"
TWILIO_FROM_NUMBER = "+1415xxxxxxx"
ALERT_PHONE_NUMBER = "+91xxxxxxxxxx"</pre>
          <b style="color:#f1f5f9">Step 4:</b> Restart the Streamlit app — alerts activate automatically
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown('<div style="font-size:13px;font-weight:600;color:#f1f5f9;margin-bottom:10px">Alert Configuration</div>', unsafe_allow_html=True)

        ph = st.text_input("Your Phone Number", value=st.session_state.phone_number,
                           placeholder="+919876543210",
                           help="Include country code. E.g. +919876543210 for India")
        if ph != st.session_state.phone_number:
            st.session_state.phone_number = ph
            alert_sys.update_phone(ph)

        alert_on = st.toggle("Enable SMS Alerts", value=st.session_state.alert_enabled)
        st.session_state.alert_enabled = alert_on

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("📱 Send Test SMS", use_container_width=True):
            r = alert_sys.send(
                level="INFO",
                fault_type="TEST MESSAGE",
                action="No action — this is a test",
                belief_critical=0.01,
                sensor_info="PS1",
                phone_override=ph or None,
            )
            if r["sent"]:
                st.success(f"Test SMS sent to {ph}")
            else:
                st.warning(f"Not sent: {r['reason']}\n\nMessage preview:\n{r['body']}")

        st.markdown('<div style="font-size:10px;color:#6b7280;letter-spacing:1px;text-transform:uppercase;margin:16px 0 8px">Alert Thresholds</div>', unsafe_allow_html=True)
        st.markdown("""
        <div style="font-size:11px;color:#94a3b8;line-height:2.0">
          🔴 <b style="color:#ef4444">CRITICAL</b> — P(failure) > 35% or Severity = 3<br>
          &nbsp;&nbsp;&nbsp;&nbsp;Cooldown: 5 minutes between alerts<br>
          🟡 <b style="color:#f59e0b">WARNING</b> — P(progressive) > 45% or Severity = 2<br>
          &nbsp;&nbsp;&nbsp;&nbsp;Cooldown: 10 minutes between alerts<br>
          🟢 <b style="color:#10b981">INFO</b> — Below warning threshold<br>
          &nbsp;&nbsp;&nbsp;&nbsp;Cooldown: 30 minutes between alerts
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div style="font-size:13px;font-weight:600;color:#f1f5f9;margin-bottom:10px">Alert Log</div>', unsafe_allow_html=True)
    if alert_sys.log:
        df_al = pd.DataFrame(alert_sys.log)
        st.dataframe(df_al[["time","level","fault","action","sent","reason"]],
                     use_container_width=True, hide_index=True)
    else:
        st.markdown('<div style="color:#6b7280;font-size:13px">No alerts generated yet.</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE: MODEL MANAGER
# ═══════════════════════════════════════════════════════════════════════════
elif "Model" in page_name:
    st.markdown('<div style="font-size:20px;font-weight:700;color:#f1f5f9;padding:8px 0 16px">⚙ MODEL MANAGER & SYSTEM INFO</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["MODEL STATUS", "UPLOAD MODELS", "EXPORT & REPORTS"])

    with tab1:
        c1,c2,c3,c4,c5 = st.columns(5)
        c1.metric("FAULT DETECTOR", "LOADED" if pipeline._loaded else "DEMO")
        c2.metric("RAPS CALIBRATION", "LOADED" if pipeline.raps else "NOT LOADED")
        c3.metric("CAUSAL GRAPH", pipeline.causal_edges()[1] if pipeline.rhino else "DEFAULT")
        c4.metric("POMDP POLICY", "LOADED" if pipeline.pomdp.alpha_vectors is not None else "HEURISTIC")
        c5.metric("SMS ALERTS", "ACTIVE" if alert_sys.is_configured else "NOT CONFIGURED")

        st.markdown("<br>", unsafe_allow_html=True)

        import torch, platform
        sysinfo = [
            ("Python", platform.python_version()),
            ("PyTorch", torch.__version__),
            ("Device", pipeline.device),
            ("CUDA", "Available" if torch.cuda.is_available() else "CPU only"),
            ("Model path", "models/hydraulic_model.pt"),
            ("Window size", "100 samples (1 second at 100Hz)"),
            ("Sensors", "8 (PS1–PS6, FS1, VS1)"),
            ("POMDP states", "5"),
            ("POMDP actions", "5"),
        ]
        df_sys = pd.DataFrame(sysinfo, columns=["Parameter", "Value"])
        st.dataframe(df_sys, use_container_width=True, hide_index=True)

    with tab2:
        st.markdown("""
        <div style="background:#0d1117;border:1px solid #1f2937;border-radius:8px;padding:14px;font-size:12px;color:#94a3b8;line-height:2.0;margin-bottom:16px">
          Train models on Kaggle → Download .pt/.pkl files → Upload here → Reload pipeline<br>
          <b style="color:#f1f5f9">Required files:</b> hydraulic_model.pt, raps_calibration.pkl, iql_policy.pt, rhino_graph.pkl
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            mf = st.file_uploader("Upload hydraulic_model.pt", type=["pt","pth"])
            if mf:
                Path("models").mkdir(exist_ok=True)
                open("models/hydraulic_model.pt","wb").write(mf.read())
                st.success("Saved: models/hydraulic_model.pt")

            rf = st.file_uploader("Upload raps_calibration.pkl", type=["pkl"])
            if rf:
                Path("models").mkdir(exist_ok=True)
                open("models/raps_calibration.pkl","wb").write(rf.read())
                st.success("Saved: models/raps_calibration.pkl")

        with c2:
            iq = st.file_uploader("Upload iql_policy.pt", type=["pt","pth"])
            st.caption("⚠ Saved to disk, but not yet consulted by the live decision engine — see README § Model Architecture.")
            if iq:
                Path("models").mkdir(exist_ok=True)
                open("models/iql_policy.pt","wb").write(iq.read())
                st.success("Saved: models/iql_policy.pt")

            rh = st.file_uploader("Upload rhino_graph.pkl", type=["pkl"])
            if rh:
                Path("models").mkdir(exist_ok=True)
                open("models/rhino_graph.pkl","wb").write(rh.read())
                st.success("Saved: models/rhino_graph.pkl")

        if st.button("🔄 RELOAD PIPELINE", use_container_width=True):
            pipeline.load()
            st.success("Pipeline reloaded with new models.")

    with tab3:
        st.markdown('<div style="font-size:13px;font-weight:600;color:#f1f5f9;margin-bottom:10px">Export Reports</div>', unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            if st.session_state.maintenance_log:
                df_ml = pd.DataFrame(st.session_state.maintenance_log)
                st.download_button("⬇ Maintenance Log CSV",
                                   data=df_ml.to_csv(index=False).encode(),
                                   file_name=f"maintenance_log_{datetime.date.today()}.csv",
                                   mime="text/csv", use_container_width=True)
        with c2:
            if st.session_state.event_timeline:
                df_ev = pd.DataFrame(st.session_state.event_timeline)
                st.download_button("⬇ Event Timeline CSV",
                                   data=df_ev.to_csv(index=False).encode(),
                                   file_name=f"events_{datetime.date.today()}.csv",
                                   mime="text/csv", use_container_width=True)
        with c3:
            if alert_sys.log:
                df_al = pd.DataFrame(alert_sys.log)
                st.download_button("⬇ Alert Log CSV",
                                   data=df_al.to_csv(index=False).encode(),
                                   file_name=f"alerts_{datetime.date.today()}.csv",
                                   mime="text/csv", use_container_width=True)

        st.markdown("---")
        st.markdown('<div style="font-size:13px;font-weight:600;color:#f1f5f9;margin-bottom:10px">Current Diagnostic Report (JSON)</div>', unsafe_allow_html=True)
        report = {
            "generated": _ts(),
            "step": st.session_state.step,
            "severity": severity_label(result["severity_idx"]),
            "severity_idx": result["severity_idx"],
            "prediction_set": result["pred_set"],
            "uncertainty": result["uncertainty_label"],
            "belief": {STATE_NAMES[i]: round(result["belief"][i],4) for i in range(5)},
            "dominant_state": STATE_NAMES[result["dominant_state"]],
            "action": result["action_name"],
            "attribution": result["attribution"],
            "exp_30d_cost": round(result["exp_cost_30d"], 2),
        }
        report_json = json.dumps(report, indent=2)
        st.code(report_json, language="json")
        st.download_button("⬇ Download JSON Report",
                           data=report_json.encode(),
                           file_name=f"diagnostic_{_ts().replace(':','-').replace(' ','_')}.json",
                           mime="application/json", use_container_width=False)

# ── Auto-refresh when running ────────────────────────────────────────────────
if st.session_state.running and "Dashboard" not in page_name and "Live Monitor" not in page_name:
    time.sleep(2); st.rerun()
