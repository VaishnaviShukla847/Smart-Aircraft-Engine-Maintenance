import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
import os

st.set_page_config(
    page_title="Aircraft Engine Predictive Maintenance",
    page_icon="✈️",
    layout="wide"
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #080d14; }
    .block-container { padding: 2rem 3rem 3rem; }

    section[data-testid="stSidebar"] {
        background-color: #0d1520 !important;
        border-right: 1px solid #1e2d40;
    }

    h1, h2, h3 { color: #e2e8f0 !important; }

    .section-header {
        font-size: 1rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #38bdf8;
        margin: 2rem 0 1rem;
    }

    .kpi-card {
        background: #0d1825;
        border: 1px solid #1e3048;
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        text-align: center;
    }
    .kpi-label {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #4a6880;
        margin-bottom: 0.4rem;
    }
    .kpi-value {
        font-size: 2.1rem;
        font-weight: 800;
        line-height: 1;
    }

    .model-best {
        background: #0d1f12;
        border: 1px solid #1a4028;
        border-left: 3px solid #22c55e;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        color: #4ade80;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 0.75rem;
    }

    .stDataFrame { border-radius: 10px; overflow: hidden; }
    div[data-testid="stMetric"] { background: #0d1825; border-radius: 12px; padding: 1rem; border: 1px solid #1e3048; }
    div[data-testid="stMetric"] label { color: #64748b !important; font-size: 0.75rem !important; text-transform: uppercase; letter-spacing: 0.08em; }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] { color: #f1f5f9 !important; font-size: 1.8rem !important; font-weight: 800 !important; }

    .hr { border: none; border-top: 1px solid #131f30; margin: 1.5rem 0; }

    .status-badge {
        display: inline-block;
        padding: 5px 18px;
        border-radius: 30px;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.05em;
    }

    footer { display: none; }
</style>
""", unsafe_allow_html=True)

# ── Load Data ─────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
csv_path = os.path.join(BASE_DIR, "results", "engine_health_report.csv")
df = pd.read_csv(csv_path)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 1rem 0 0.5rem;'>
        <div style='font-size:1.6rem; font-weight:800; color:#38bdf8; letter-spacing:-0.5px;'>✈️ AEM</div>
        <div style='font-size:0.72rem; color:#4a6880; text-transform:uppercase; letter-spacing:0.12em; margin-top:2px;'>Predictive Maintenance</div>
    </div>
    <hr style='border:none; border-top:1px solid #1e2d40; margin:1rem 0;'>
    """, unsafe_allow_html=True)

    st.markdown("<div style='color:#94a3b8; font-size:0.78rem; font-weight:600; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.5rem;'>Dataset</div>", unsafe_allow_html=True)
    st.markdown("<div style='color:#e2e8f0; font-size:0.9rem; margin-bottom:1rem;'>NASA C-MAPSS</div>", unsafe_allow_html=True)

    st.markdown("<div style='color:#94a3b8; font-size:0.78rem; font-weight:600; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.5rem;'>Models Trained</div>", unsafe_allow_html=True)
    for m in ["Random Forest", "XGBoost", "LSTM"]:
        is_best = m == "LSTM"
        color = "#4ade80" if is_best else "#64748b"
        bg = "#0d1f12" if is_best else "transparent"
        border = "#22c55e" if is_best else "#1e2d40"
        badge = " ★ Best" if is_best else ""
        st.markdown(f"""
        <div style='background:{bg}; border:1px solid {border}; border-radius:8px;
             padding:7px 12px; margin-bottom:6px; font-size:0.83rem; color:{color};
             display:flex; justify-content:space-between;'>
            <span>{m}</span><span style='font-size:0.7rem; opacity:0.8;'>{badge}</span>
        </div>""", unsafe_allow_html=True)

    st.markdown("<hr style='border:none; border-top:1px solid #1e2d40; margin:1rem 0;'>", unsafe_allow_html=True)
    st.markdown("<div style='color:#94a3b8; font-size:0.78rem; font-weight:600; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.75rem;'>Best Model Metrics</div>", unsafe_allow_html=True)

    for label, val, color in [("MAE", "19.98", "#38bdf8"), ("RMSE", "29.73", "#a78bfa"), ("R²", "0.763", "#4ade80")]:
        st.markdown(f"""
        <div style='display:flex; justify-content:space-between; align-items:center;
             padding:6px 0; border-bottom:1px solid #131f30;'>
            <span style='color:#64748b; font-size:0.8rem;'>{label}</span>
            <span style='color:{color}; font-size:1rem; font-weight:700;'>{val}</span>
        </div>""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='margin-bottom:0.25rem;'>
    <span style='font-size:2rem; font-weight:800; color:#e2e8f0; letter-spacing:-0.5px;'>
        Aircraft Engine Predictive Maintenance
    </span>
</div>
<p style='color:#4a6880; font-size:0.92rem; margin-top:0; margin-bottom:1.5rem;'>
    RUL Prediction · Health Classification · Maintenance Scheduling — NASA C-MAPSS · LSTM
</p>
""", unsafe_allow_html=True)

# ── Model Comparison ──────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>🏆 Model Comparison</div>", unsafe_allow_html=True)

comparison = pd.DataFrame({
    "Model": ["Random Forest", "XGBoost", "LSTM ★ Best"],
    "MAE ↓": [24.7, 21.3, 19.98],
    "RMSE ↓": [35.4, 31.8, 29.73],
    "R² ↑": [0.710, 0.740, 0.763]
})

st.dataframe(
    comparison.style
        .highlight_max(subset=["R² ↑"], color="#0d3320")
        .highlight_min(subset=["MAE ↓", "RMSE ↓"], color="#0d3320")
        .set_properties(**{"background-color": "#0a1520", "color": "#cbd5e1", "border": "1px solid #1e3048"})
        .set_table_styles([{"selector": "th", "props": [("background-color", "#0d1825"), ("color", "#38bdf8"), ("font-size", "0.78rem"), ("text-transform", "uppercase"), ("letter-spacing", "0.08em")]}]),
    use_container_width=True,
    hide_index=True
)

st.markdown("<div class='hr'></div>", unsafe_allow_html=True)

# ── Dataset Preview ───────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>📋 Dataset Preview</div>", unsafe_allow_html=True)
st.dataframe(df.head(), use_container_width=True)

st.markdown("<div class='hr'></div>", unsafe_allow_html=True)

# ── KPI Cards ─────────────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>📊 Fleet Summary</div>", unsafe_allow_html=True)

total = len(df)
healthy = int((df["Health"] == "Healthy").sum())
critical = int((df["Health"] == "Critical").sum())
avg_rul = round(df["RUL"].mean(), 1) if "RUL" in df.columns else "N/A"

c1, c2, c3, c4 = st.columns(4)
kpis = [
    (c1, "Total Records", total, "#38bdf8"),
    (c2, "Healthy Engines", healthy, "#4ade80"),
    (c3, "Critical Engines", critical, "#f87171"),
    (c4, "Avg. RUL (cycles)", avg_rul, "#a78bfa"),
]
for col, label, val, color in kpis:
    with col:
        st.markdown(f"""
        <div class='kpi-card'>
            <div class='kpi-label'>{label}</div>
            <div class='kpi-value' style='color:{color};'>{val}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<div class='hr'></div>", unsafe_allow_html=True)

# ── Charts ────────────────────────────────────────────────────────────────────
CHART_BG = "#080d14"
SURFACE  = "#0d1825"
GRID_CLR = "#131f30"
TEXT_CLR = "#64748b"

def style_ax(ax, fig):
    fig.patch.set_facecolor(CHART_BG)
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=TEXT_CLR, labelsize=10)
    ax.xaxis.label.set_color(TEXT_CLR)
    ax.yaxis.label.set_color(TEXT_CLR)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_CLR)
    ax.grid(axis="y", color=GRID_CLR, linewidth=0.6, linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)

st.markdown("<div class='section-header'>📈 Health & Maintenance Distribution</div>", unsafe_allow_html=True)

col_a, col_b = st.columns(2)

with col_a:
    health_counts = df["Health"].value_counts()
    H_COLORS = {"Healthy": "#4ade80", "Warning": "#facc15", "Degraded": "#fb923c", "Critical": "#f87171"}
    bar_colors = [H_COLORS.get(h, "#38bdf8") for h in health_counts.index]

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    bars = ax.bar(health_counts.index, health_counts.values,
                  color=bar_colors, width=0.45, edgecolor="none", zorder=3)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                str(int(bar.get_height())), ha="center", va="bottom",
                color="#e2e8f0", fontsize=11, fontweight="bold")
    ax.set_ylabel("Engine Count", color=TEXT_CLR, fontsize=10)
    ax.set_title("Engine Health Status", color="#94a3b8", fontsize=11, pad=10)
    style_ax(ax, fig)
    plt.tight_layout()
    st.pyplot(fig)

with col_b:
    rec_counts = df["Recommendation"].value_counts()
    palette = ["#38bdf8", "#a78bfa", "#fb923c", "#4ade80", "#f87171", "#facc15"]
    rec_colors = [palette[i % len(palette)] for i in range(len(rec_counts))]

    fig2, ax2 = plt.subplots(figsize=(5.5, 3.8))
    bars2 = ax2.bar(rec_counts.index, rec_counts.values,
                    color=rec_colors, width=0.45, edgecolor="none", zorder=3)
    for bar in bars2:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 str(int(bar.get_height())), ha="center", va="bottom",
                 color="#e2e8f0", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Engine Count", color=TEXT_CLR, fontsize=10)
    ax2.set_title("Maintenance Recommendations", color="#94a3b8", fontsize=11, pad=10)
    style_ax(ax2, fig2)
    plt.xticks(rotation=15, ha="right", color=TEXT_CLR, fontsize=9)
    plt.tight_layout()
    st.pyplot(fig2)

# ── RUL Distribution ──────────────────────────────────────────────────────────
if "RUL" in df.columns:
    st.markdown("<div class='hr'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'>📉 RUL Distribution</div>", unsafe_allow_html=True)

    fig_rul = px.histogram(
        df, x="RUL", nbins=40,
        color_discrete_sequence=["#38bdf8"]
    )
    fig_rul.update_layout(
        paper_bgcolor="#080d14",
        plot_bgcolor="#0d1825",
        font=dict(color="#64748b", size=11),
        bargap=0.05,
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis=dict(gridcolor="#131f30", linecolor="#131f30", title_font_color="#64748b"),
        yaxis=dict(gridcolor="#131f30", linecolor="#131f30", title_font_color="#64748b"),
        hoverlabel=dict(bgcolor="#0d1825", font_color="#e2e8f0", bordercolor="#1e3048")
    )
    fig_rul.update_traces(marker_line_width=0)
    st.plotly_chart(fig_rul, use_container_width=True)

# ── Engine Search ─────────────────────────────────────────────────────────────
st.markdown("<div class='hr'></div>", unsafe_allow_html=True)
st.markdown("<div class='section-header'>🔍 Engine Inspector</div>", unsafe_allow_html=True)

row_number = st.number_input(
    "Enter Row Number",
    min_value=0,
    max_value=len(df) - 1,
    value=0
)
selected_row = df.iloc[row_number]

# Health badge
health_val = selected_row.get("Health", "Unknown")
BADGE = {
    "Healthy":  ("#4ade80", "#0d2618", "#166534"),
    "Warning":  ("#facc15", "#1c1a08", "#854d0e"),
    "Degraded": ("#fb923c", "#1c1108", "#9a3412"),
    "Critical": ("#f87171", "#1c0a0a", "#991b1b"),
}
txt_c, bg_c, br_c = BADGE.get(health_val, ("#94a3b8", "#111827", "#374151"))
st.markdown(f"""
<span style='background:{bg_c}; color:{txt_c}; border:1px solid {br_c};
    padding:5px 16px; border-radius:30px; font-size:0.8rem; font-weight:700;
    letter-spacing:0.06em;'>● {health_val}</span>
<br><br>
""", unsafe_allow_html=True)

# Field grid
fields = selected_row.index.tolist()
mid = (len(fields) + 1) // 2
left_fields, right_fields = fields[:mid], fields[mid:]

col_l, col_r = st.columns(2)
for col, fset in [(col_l, left_fields), (col_r, right_fields)]:
    with col:
        for field in fset:
            st.markdown(f"""
            <div style='padding:8px 0; border-bottom:1px solid #0e1c2e;'>
                <div style='color:#334d66; font-size:0.7rem; font-weight:700;
                     text-transform:uppercase; letter-spacing:0.1em; margin-bottom:2px;'>
                     {field}</div>
                <div style='color:#cbd5e1; font-size:0.95rem; font-weight:500;'>
                     {selected_row[field]}</div>
            </div>""", unsafe_allow_html=True)

# ── RUL Gauge ─────────────────────────────────────────────────────────────────
if "RUL" in df.columns:
    st.markdown("<div class='hr'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'>🎯 RUL Gauge</div>", unsafe_allow_html=True)

    rul = float(selected_row["RUL"])
    gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=rul,
        delta={"reference": df["RUL"].mean(), "valueformat": ".1f",
               "font": {"color": "#94a3b8", "size": 14}},
        number={"font": {"color": "#e2e8f0", "size": 48, "family": "monospace"}},
        title={"text": "Predicted RUL (Cycles)", "font": {"color": "#64748b", "size": 13}},
        gauge={
            "axis": {"range": [0, 150], "tickcolor": "#334155",
                     "tickfont": {"color": "#64748b", "size": 10}},
            "bar": {"color": "#38bdf8", "thickness": 0.25},
            "bgcolor": "#0d1825",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 30],   "color": "#1c0a0a"},
                {"range": [30, 70],  "color": "#1c1a08"},
                {"range": [70, 150], "color": "#0d2618"},
            ],
            "threshold": {
                "line": {"color": "#f87171", "width": 2},
                "thickness": 0.7,
                "value": 30
            }
        }
    ))
    gauge.update_layout(
        paper_bgcolor="#080d14",
        font={"color": "#64748b"},
        margin=dict(l=30, r=30, t=30, b=10),
        height=280
    )
    st.plotly_chart(gauge, use_container_width=True)

# ── Status & Recommendation ───────────────────────────────────────────────────
st.markdown("<div class='hr'></div>", unsafe_allow_html=True)

col_s, col_r2 = st.columns([1, 2])

with col_s:
    st.markdown("<div class='section-header'>🚦 Current Status</div>", unsafe_allow_html=True)
    health = selected_row["Health"]
    if health == "Healthy":
        st.success(f"🟢 {health}")
    elif health == "Warning":
        st.warning(f"🟡 {health}")
    else:
        st.error(f"🔴 {health}")

with col_r2:
    st.markdown("<div class='section-header'>🛠 Recommendation</div>", unsafe_allow_html=True)
    rec = selected_row["Recommendation"]
    st.markdown(f"""
    <div style='background:#0d1420; border:1px solid #1e3048; border-left:3px solid #38bdf8;
         border-radius:10px; padding:1rem 1.25rem; color:#94a3b8; font-size:0.92rem;
         line-height:1.6;'>
        {rec}
    </div>""", unsafe_allow_html=True)

# ── Download ──────────────────────────────────────────────────────────────────
st.markdown("<div class='hr'></div>", unsafe_allow_html=True)

report = f"""AIRCRAFT ENGINE HEALTH REPORT
{'='*40}
Health Status    : {selected_row['Health']}
Recommendation   : {selected_row['Recommendation']}
{'RUL              : ' + str(selected_row['RUL']) if 'RUL' in selected_row else ''}
{'='*40}
NASA C-MAPSS · LSTM Prediction
"""

st.download_button(
    label="📥 Download Engine Report",
    data=report,
    file_name=f"engine_report_row{row_number}.txt",
    mime="text/plain"
)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='margin-top:3rem; text-align:center; padding:1.5rem 0;
     border-top:1px solid #0e1c2e;'>
    <div style='font-size:0.95rem; font-weight:700; color:#334d66; letter-spacing:0.05em;'>
        Aircraft Engine Predictive Maintenance System
    </div>
    <div style='font-size:0.78rem; color:#1e3048; margin-top:4px;'>
        NASA C-MAPSS Dataset · LSTM-Based Remaining Useful Life Prediction
    </div>
</div>
""", unsafe_allow_html=True)