"""
All Plotly visualization functions for the Streamlit UI.
Dark industrial theme throughout.
"""
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
from typing import Any, List, Dict, Optional, cast


# ── THEME ────────────────────────────────────────────────────────────────────
BG      = "#060810"
CARD_BG = "#0e1420"
BORDER  = "#162030"
AMBER   = "#f0a500"
CYAN    = "#00e5ff"
LIME    = "#b8f500"
ROSE    = "#ff4f6d"
VIOLET  = "#a78bfa"
SKY     = "#38bdf8"
MUTED   = "#6b8098"
TEXT    = "#dce8f0"
STATE_COLORS = ["#00e676", "#38bdf8", "#f0a500", "#a78bfa", "#ff4f6d"]

PLOTLY_LAYOUT = cast(Any, dict(
    paper_bgcolor=CARD_BG,
    plot_bgcolor =CARD_BG,
    font=dict(color=TEXT, family="JetBrains Mono, Courier New, monospace", size=11),
    margin=dict(l=40, r=20, t=40, b=40),
    xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER),
    yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER),
))


def _apply_theme(fig: go.Figure) -> go.Figure:
    fig.update_layout(**PLOTLY_LAYOUT)
    return fig


# ── SENSOR GAUGES ────────────────────────────────────────────────────────────
def sensor_gauge(value: float, nominal: float, name: str,
                 unit: str, std: float) -> go.Figure:
    """Single gauge showing current sensor reading vs nominal range."""
    z_score  = abs(value - nominal) / (std + 1e-8)
    color    = LIME if z_score < 1.5 else (AMBER if z_score < 2.5 else ROSE)
    pct      = min(max((value / (nominal * 2)) * 100, 0), 100)

    fig = go.Figure(go.Indicator(
        mode  = "gauge+number+delta",
        value = round(value, 2),
        delta = {"reference": nominal, "valueformat": ".2f"},
        number= {"suffix": f" {unit}", "font": {"size": 18, "color": color}},
        title = {"text": name, "font": {"size": 12, "color": MUTED}},
        gauge = {
            "axis":      {"range": [0, nominal * 2], "tickcolor": MUTED,
                          "tickfont": {"size": 9}},
            "bar":       {"color": color, "thickness": 0.25},
            "bgcolor":   BORDER,
            "borderwidth": 0,
            "steps": [
                {"range": [0, nominal * 0.85],           "color": "#0a1020"},
                {"range": [nominal * 0.85, nominal * 1.15],"color": "#0f1a18"},
                {"range": [nominal * 1.15, nominal * 2],  "color": "#1a0a0a"},
            ],
            "threshold": {"line": {"color": AMBER, "width": 2},
                          "value": nominal},
        }
    ))
    fig.update_layout(
        paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG,
        height=160, margin=dict(l=10, r=10, t=30, b=10),
        font=dict(color=TEXT, size=10),
    )
    return fig


# ── BELIEF STATE BAR ─────────────────────────────────────────────────────────
def belief_bar(belief: List[float]) -> go.Figure:
    """Horizontal belief distribution bar chart."""
    STATE_NAMES = ["Healthy", "Early Deg.", "Progressive", "Sensor Anomaly", "Critical"]
    fig = go.Figure(go.Bar(
        x    = belief,
        y    = STATE_NAMES,
        orientation = "h",
        marker_color = STATE_COLORS,
        marker_line_width = 0,
        text = [f"{b:.1%}" for b in belief],
        textposition = "inside",
        textfont = dict(size=10, color="#000"),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=200,
        title=dict(text="HEALTH STATE BELIEF", font=dict(size=11, color=MUTED)),
        xaxis=dict(range=[0,1], tickformat=".0%", gridcolor=BORDER),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"),
        showlegend=False,
    )
    return fig


# ── BELIEF TRAJECTORY ────────────────────────────────────────────────────────
def belief_trajectory(history: List[Dict]) -> go.Figure:
    """Stacked area chart of belief over last N steps."""
    if len(history) < 2:
        return go.Figure()

    STATE_NAMES = ["Healthy", "Early Deg.", "Progressive", "Sensor Anom.", "Critical"]
    n = len(history)
    xs = list(range(n))
    fig = go.Figure()
    for i, (name, color) in enumerate(zip(STATE_NAMES, STATE_COLORS)):
        ys = [h["belief"][i] for h in history]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, name=name,
            stackgroup="one",
            fillcolor=color + "80",
            line=dict(color=color, width=1),
            hovertemplate=f"{name}: %{{y:.1%}}<extra></extra>",
        ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=250,
        title=dict(text="BELIEF STATE TRAJECTORY (LAST 200 STEPS)",
                   font=dict(size=11, color=MUTED)),
        xaxis=dict(title="Step", gridcolor=BORDER),
        yaxis=dict(range=[0,1], tickformat=".0%", gridcolor=BORDER),
        legend=dict(orientation="h", y=-0.25, font=dict(size=9)),
        hovermode="x unified",
    )
    return fig


# ── SEVERITY PROBABILITY ─────────────────────────────────────────────────────
def severity_prob_bar(probs: np.ndarray, pred_set: List[int]) -> go.Figure:
    """Bar chart of severity probabilities with prediction set highlighted."""
    labels = ["Severity 0\n(Healthy)", "Severity 1\n(Slight)",
              "Severity 2\n(Moderate)", "Severity 3\n(Severe)"]
    colors = [LIME if i in pred_set else BORDER for i in range(4)]
    borders = [LIME if i in pred_set else CARD_BG for i in range(4)]

    fig = go.Figure(go.Bar(
        x=labels, y=probs,
        marker_color=colors,
        marker_line_color=borders,
        marker_line_width=2,
        text=[f"{p:.1%}" for p in probs],
        textposition="outside",
        textfont=dict(size=10, color=TEXT),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=220,
        title=dict(text="SEVERITY DISTRIBUTION (RAPS set highlighted)",
                   font=dict(size=11, color=MUTED)),
        yaxis=dict(range=[0,1.1], tickformat=".0%"),
        showlegend=False,
    )
    return fig


# ── SENSOR WAVEFORM ──────────────────────────────────────────────────────────
def sensor_waveform(window: np.ndarray,
                    sensor_names: List[str],
                    selected: Optional[List[int]] = None) -> go.Figure:
    """Multi-sensor waveform for the last window."""
    T = window.shape[0]
    t = np.arange(T) / 100.0  # 100Hz → seconds
    if selected is None:
        selected = list(range(min(4, window.shape[1])))

    palette = [CYAN, AMBER, LIME, ROSE, VIOLET, SKY, "#ff9f50", "#50ffa0"]
    fig = make_subplots(rows=len(selected), cols=1, shared_xaxes=True,
                        vertical_spacing=0.04)
    for row, idx in enumerate(selected, 1):
        fig.add_trace(go.Scatter(
            x=t, y=window[:, idx],
            line=dict(color=palette[idx % len(palette)], width=1.2),
            name=sensor_names[idx],
            hovertemplate=f"{sensor_names[idx]}: %{{y:.3f}}<extra></extra>",
        ), row=row, col=1)
        fig.update_yaxes(title_text=sensor_names[idx], row=row, col=1,
                         gridcolor=BORDER, linecolor=BORDER,
                         title_font=dict(size=9, color=MUTED))
        fig.update_xaxes(gridcolor=BORDER, row=row, col=1)

    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=60 + 90 * len(selected),
        title=dict(text="SENSOR WAVEFORM — CURRENT WINDOW",
                   font=dict(size=11, color=MUTED)),
        showlegend=False,
        paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG,
        margin=dict(l=60, r=20, t=40, b=30),
    )
    return fig


# ── CAUSAL ATTRIBUTION BAR ───────────────────────────────────────────────────
def causal_attribution_chart(attribution: Dict[str, float]) -> go.Figure:
    """Horizontal bar showing causal attribution scores per sensor."""
    names  = list(attribution.keys())
    values = list(attribution.values())
    colors = [ROSE if v > 0.6 else (AMBER if v > 0.3 else LIME) for v in values]

    # Sort by value
    pairs  = sorted(zip(values, names, colors), reverse=True)
    values, names, colors = zip(*pairs)

    fig = go.Figure(go.Bar(
        x    = values,
        y    = names,
        orientation = "h",
        marker_color = colors,
        marker_line_width = 0,
        text = [f"{v:.3f}" for v in values],
        textposition = "outside",
        textfont = dict(size=10, color=TEXT),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=220,
        title=dict(text="CAUSAL ATTRIBUTION SCORE (Counterfactual contribution)",
                   font=dict(size=11, color=MUTED)),
        xaxis=dict(range=[0, 1.15], title="Anomaly contribution"),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"),
    )
    return fig


# ── ACTION COST COMPARISON ───────────────────────────────────────────────────
def action_cost_chart(action_costs: List[float], recommended: int) -> go.Figure:
    ACTION_NAMES = ["Continue", "Schedule Maint.", "Emergency", "Inspect Sensor", "Human Review"]
    colors = [AMBER if i == recommended else MUTED for i in range(len(action_costs))]
    fig = go.Figure(go.Bar(
        x = ACTION_NAMES,
        y = action_costs,
        marker_color = colors,
        marker_line_width = 0,
        text = [f"£{c:,.0f}" for c in action_costs],
        textposition = "outside",
        textfont = dict(size=10, color=TEXT),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=230,
        title=dict(text="EXPECTED COST PER ACTION (vs belief state)",
                   font=dict(size=11, color=MUTED)),
        yaxis=dict(title="Expected cost (£)"),
    )
    return fig


# ── DEGRADATION TRAJECTORY ───────────────────────────────────────────────────
def degradation_trajectory(trajectory: np.ndarray,
                            sensor_names: List[str],
                            sensor_idx: int = 7) -> go.Figure:
    """Single sensor degradation trajectory over time."""
    t = np.arange(len(trajectory))
    y = trajectory[:, sensor_idx]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t, y=y,
        line=dict(color=AMBER, width=2),
        fill="tozeroy",
        fillcolor=AMBER + "18",
        name=sensor_names[sensor_idx],
        hovertemplate=f"Step %{{x}}: %{{y:.3f}}<extra></extra>",
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=220,
        title=dict(text=f"DEGRADATION TRAJECTORY — {sensor_names[sensor_idx]}",
                   font=dict(size=11, color=MUTED)),
        xaxis=dict(title="Time step"),
        yaxis=dict(title="Sensor value"),
    )
    return fig


# ── CWT SCALOGRAM ────────────────────────────────────────────────────────────
def cwt_heatmap(scalogram: np.ndarray) -> go.Figure:
    """Heatmap of CWT scalogram."""
    fig = go.Figure(go.Heatmap(
        z=scalogram,
        colorscale="Viridis",
        showscale=True,
        colorbar=dict(tickfont=dict(size=9, color=MUTED), len=0.8),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=200,
        title=dict(text="CWT SCALOGRAM — VIBRATION CHANNEL",
                   font=dict(size=11, color=MUTED)),
        xaxis=dict(title="Time (samples)"),
        yaxis=dict(title="Scale"),
    )
    return fig


# ── MODEL TRAINING HISTORY ───────────────────────────────────────────────────
def training_history(train_loss: List[float], val_loss: List[float],
                     val_f1: List[float]) -> go.Figure:
    epochs = list(range(1, len(train_loss) + 1))
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["LOSS", "VALIDATION F1"])
    fig.add_trace(go.Scatter(x=epochs, y=train_loss,
                             name="Train Loss", line=dict(color=AMBER, width=2)),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=epochs, y=val_loss,
                             name="Val Loss", line=dict(color=CYAN, width=2,
                             dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=epochs, y=val_f1,
                             name="Val F1", line=dict(color=LIME, width=2)),
                  row=1, col=2)
    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=280,
        title=dict(text="TRAINING HISTORY",
                   font=dict(size=11, color=MUTED)),
    )
    for r, c in [(1,1),(1,2)]:
        fig.update_xaxes(gridcolor=BORDER, row=r, col=c)
        fig.update_yaxes(gridcolor=BORDER, row=r, col=c)
    return fig
