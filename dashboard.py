"""
=============================================================
  DEMAND FORECASTING AI DASHBOARD
  Enterprise-Grade Sales Prediction & Trend Analysis
  Powered by PyTorch LSTM / BiLSTM
=============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG & CUSTOM CSS
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Demand Forecasting AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    /* ── Global Reset ── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a3e 40%, #24243e 100%);
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #13112b 0%, #1c1a3a 100%) !important;
        border-right: 1px solid rgba(99, 102, 241, 0.15);
    }
    [data-testid="stSidebar"] .stMarkdown h1,
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3 {
        color: #a78bfa !important;
    }
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stMarkdown label {
        color: #c4b5fd !important;
    }

    /* ── Hero Header ── */
    .hero-header {
        text-align: center;
        padding: 2rem 1rem 1rem;
    }
    .hero-header h1 {
        font-size: 2.6rem;
        font-weight: 900;
        background: linear-gradient(135deg, #818cf8 0%, #c084fc 40%, #f472b6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.25rem;
        letter-spacing: -0.5px;
    }
    .hero-header p {
        color: #94a3b8;
        font-size: 1rem;
        font-weight: 400;
    }

    /* ── Glass Cards ── */
    .glass-card {
        background: rgba(30, 27, 75, 0.55);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        transition: transform 0.25s ease, box-shadow 0.25s ease;
    }
    .glass-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 40px rgba(99, 102, 241, 0.15);
    }

    /* ── KPI Metric Boxes ── */
    .kpi-row {
        display: flex;
        gap: 1rem;
        margin: 1rem 0;
    }
    .kpi-box {
        flex: 1;
        background: rgba(30, 27, 75, 0.6);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        text-align: center;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .kpi-box:hover {
        transform: translateY(-3px);
        border-color: rgba(167, 139, 250, 0.5);
    }
    .kpi-box .kpi-label {
        font-size: 0.75rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        font-weight: 600;
        margin-bottom: 0.35rem;
    }
    .kpi-box .kpi-value {
        font-size: 1.9rem;
        font-weight: 800;
        background: linear-gradient(135deg, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .kpi-box .kpi-sub {
        font-size: 0.7rem;
        color: #64748b;
        margin-top: 0.2rem;
    }

    /* ── Top Product Ranks ── */
    .rank-card {
        display: flex;
        align-items: center;
        gap: 1rem;
        background: rgba(30, 27, 75, 0.5);
        border: 1px solid rgba(99, 102, 241, 0.15);
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.6rem;
        transition: all 0.2s ease;
    }
    .rank-card:hover {
        background: rgba(49, 46, 129, 0.4);
        border-color: rgba(167, 139, 250, 0.4);
        transform: translateX(4px);
    }
    .rank-badge {
        width: 42px; height: 42px;
        border-radius: 12px;
        display: flex; align-items: center; justify-content: center;
        font-weight: 800; font-size: 1.1rem; color: white;
        flex-shrink: 0;
    }
    .rank-1 { background: linear-gradient(135deg, #f59e0b, #f97316); }
    .rank-2 { background: linear-gradient(135deg, #8b5cf6, #a78bfa); }
    .rank-3 { background: linear-gradient(135deg, #6366f1, #818cf8); }
    .rank-4 { background: linear-gradient(135deg, #3b82f6, #60a5fa); }
    .rank-5 { background: linear-gradient(135deg, #06b6d4, #22d3ee); }
    .rank-info { flex: 1; }
    .rank-info .rank-pid {
        font-size: 0.78rem;
        color: #e2e8f0;
        font-weight: 600;
        font-family: 'Inter', monospace;
    }
    .rank-info .rank-cat {
        font-size: 0.68rem;
        color: #94a3b8;
        margin-top: 2px;
    }
    .rank-qty {
        font-size: 1.35rem;
        font-weight: 800;
        color: #a78bfa;
        text-align: right;
    }
    .rank-qty-label {
        font-size: 0.6rem;
        color: #64748b;
        text-align: right;
    }

    /* ── Section Titles ── */
    .section-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #c4b5fd;
        margin: 1.5rem 0 0.75rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .section-title::after {
        content: '';
        flex: 1;
        height: 1px;
        background: linear-gradient(90deg, rgba(99,102,241,0.3), transparent);
    }

    /* ── Hide Streamlit defaults ── */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .stDeployButton {display: none;}

    /* ── Tab styling ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background: rgba(30, 27, 75, 0.3);
        border-radius: 12px;
        padding: 0.25rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        font-weight: 600;
        color: #94a3b8;
        padding: 0.5rem 1.25rem;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(99, 102, 241, 0.2) !important;
        color: #a78bfa !important;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# MODEL DEFINITIONS (must match training scripts exactly)
# ─────────────────────────────────────────────────────────────
class DemandLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(DemandLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out


class DemandBiLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(DemandBiLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out


class DemandGRU(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(DemandGRU, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers,
                         batch_first=True, dropout=0.1 if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        out = self.fc(out[:, -1, :])
        return out


# ─────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────
FEATURES = [
    'lag_1', 'lag_3', 'lag_7',
    'rolling_avg_7d', 'rolling_avg_14d',
    'daily_revenue', 'order_count', 'avg_price',
    'day_of_week', 'month', 'is_weekend',
    'product_weight_g'
]
TARGET = 'daily_qty'
SEQ_LEN = 30
INPUT_SIZE = len(FEATURES)
HIDDEN_SIZE = 64
NUM_LAYERS = 2

PLOTLY_TEMPLATE = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(family='Inter', color='#94a3b8'),
    margin=dict(l=20, r=20, t=40, b=20),
)

AXIS_STYLE = dict(gridcolor='rgba(99,102,241,0.08)', zerolinecolor='rgba(99,102,241,0.08)')


# ─────────────────────────────────────────────────────────────
# DATA & MODEL LOADING (cached)
# ─────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv('final_features.csv')
    df.fillna(0, inplace=True)
    df['order_date'] = pd.to_datetime(df['order_date'])
    df.sort_values(by=['product_id', 'order_date'], inplace=True)
    df.drop_duplicates(subset=['product_id', 'order_date'], keep='first', inplace=True)
    return df


@st.cache_resource
def load_models():
    feature_scaler = joblib.load('feature_scaler.pkl')
    target_scaler = joblib.load('target_scaler.pkl')

    lstm_model = DemandLSTM(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS)
    lstm_model.load_state_dict(torch.load('lstm_model.pt', map_location='cpu', weights_only=True))
    lstm_model.eval()

    bilstm_model = DemandBiLSTM(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS)
    bilstm_model.load_state_dict(torch.load('bilstm_model.pt', map_location='cpu', weights_only=True))
    bilstm_model.eval()

    gru_model = DemandGRU(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS)
    gru_model.load_state_dict(torch.load('gru_model.pt', map_location='cpu', weights_only=True))
    gru_model.eval()

    return lstm_model, bilstm_model, gru_model, feature_scaler, target_scaler


# ─────────────────────────────────────────────────────────────
# PREDICTION ENGINE
# ─────────────────────────────────────────────────────────────
def predict_top_products(df, model, feature_scaler, target_scaler,
                         target_date=None, n_top=5):
    """
    For every product, take the SEQ_LEN records BEFORE target_date
    as input, predict demand ON target_date, return top-N.
    If target_date is None, uses the most recent SEQ_LEN records.
    """
    predictions = []
    target_date = pd.Timestamp(target_date) if target_date else None
    grouped = df.groupby('product_id')

    for product_id, group in grouped:
        group = group.sort_values('order_date')

        # Filter: only rows BEFORE the chosen date
        if target_date is not None:
            prior = group[group['order_date'] < target_date]
        else:
            prior = group

        if len(prior) < SEQ_LEN:
            continue

        last_seq = prior[FEATURES].tail(SEQ_LEN).values.copy()
        last_seq_scaled = feature_scaler.transform(last_seq)
        tensor_input = torch.tensor(last_seq_scaled, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            pred_scaled = model(tensor_input).item()

        pred_qty = target_scaler.inverse_transform([[pred_scaled]])[0][0]
        pred_qty = max(0, pred_qty)

        category = prior['product_category'].iloc[-1] if 'product_category' in prior.columns else ''
        avg_p = prior['avg_price'].iloc[-1]
        last_known_date = prior['order_date'].iloc[-1]
        short_tag = product_id[-6:].upper()
        cat_clean = str(category).replace('_', ' ').title() if category else 'Product'
        display_name = f"{cat_clean} #{short_tag}"

        predictions.append({
            'product_id': product_id,
            'display_name': display_name,
            'predicted_qty': round(pred_qty, 2),
            'category': category,
            'avg_price': round(avg_p, 2),
            'history_len': len(prior),
            'last_data_date': last_known_date.strftime('%b %d, %Y')
        })

    pred_df = pd.DataFrame(predictions)
    pred_df.sort_values('predicted_qty', ascending=False, inplace=True)
    return pred_df.head(n_top)


# ─────────────────────────────────────────────────────────────
# TREND ANALYSIS HELPERS
# ─────────────────────────────────────────────────────────────
def get_overall_trend(df):
    """Aggregate daily sales across all products."""
    daily = df.groupby('order_date').agg(
        total_qty=('daily_qty', 'sum'),
        total_revenue=('daily_revenue', 'sum'),
        unique_products=('product_id', 'nunique'),
        total_orders=('order_count', 'sum')
    ).reset_index().sort_values('order_date')
    return daily


def get_category_trend(df):
    """Monthly sales by category."""
    df_copy = df.copy()
    df_copy['year_month'] = df_copy['order_date'].dt.to_period('M').astype(str)
    cat_monthly = df_copy.groupby(['year_month', 'product_category']).agg(
        total_qty=('daily_qty', 'sum')
    ).reset_index()
    return cat_monthly


def get_product_history(df, product_id):
    """Get historical sales for a single product."""
    return df[df['product_id'] == product_id].sort_values('order_date')


# ─────────────────────────────────────────────────────────────
# CHART BUILDERS
# ─────────────────────────────────────────────────────────────
def create_overall_trend_chart(daily_df):
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.65, 0.35],
        subplot_titles=("Daily Sales Volume", "Daily Revenue ($)")
    )

    # Area chart - sales qty
    fig.add_trace(go.Scatter(
        x=daily_df['order_date'], y=daily_df['total_qty'],
        mode='lines',
        line=dict(color='#818cf8', width=1.5),
        fill='tozeroy',
        fillcolor='rgba(129,140,248,0.12)',
        name='Units Sold',
        hovertemplate='<b>%{x|%b %d, %Y}</b><br>Units: %{y:,.0f}<extra></extra>'
    ), row=1, col=1)

    # 7-day moving average overlay
    if len(daily_df) > 7:
        daily_df['qty_ma7'] = daily_df['total_qty'].rolling(7, min_periods=1).mean()
        fig.add_trace(go.Scatter(
            x=daily_df['order_date'], y=daily_df['qty_ma7'],
            mode='lines',
            line=dict(color='#f472b6', width=2, dash='dot'),
            name='7-day MA',
            hovertemplate='<b>%{x|%b %d, %Y}</b><br>7d Avg: %{y:,.1f}<extra></extra>'
        ), row=1, col=1)

    # Revenue bars
    fig.add_trace(go.Bar(
        x=daily_df['order_date'], y=daily_df['total_revenue'],
        marker_color='rgba(167,139,250,0.5)',
        name='Revenue',
        hovertemplate='<b>%{x|%b %d, %Y}</b><br>Revenue: $%{y:,.0f}<extra></extra>'
    ), row=2, col=1)

    fig.update_layout(
        **PLOTLY_TEMPLATE,
        height=480,
        showlegend=True,
        xaxis=AXIS_STYLE, yaxis=AXIS_STYLE,
        legend=dict(
            orientation='h', yanchor='bottom', y=1.04, xanchor='center', x=0.5,
            font=dict(size=11), bgcolor='rgba(0,0,0,0)'
        )
    )
    fig.update_annotations(font=dict(color='#c4b5fd', size=12))
    return fig


def create_category_chart(cat_df, top_n=8):
    top_cats = cat_df.groupby('product_category')['total_qty'].sum() \
        .nlargest(top_n).index.tolist()
    filtered = cat_df[cat_df['product_category'].isin(top_cats)]

    colors = ['#818cf8', '#c084fc', '#f472b6', '#fb923c',
              '#34d399', '#22d3ee', '#fbbf24', '#a78bfa']

    fig = go.Figure()
    for i, cat in enumerate(top_cats):
        subset = filtered[filtered['product_category'] == cat].sort_values('year_month')
        fig.add_trace(go.Scatter(
            x=subset['year_month'], y=subset['total_qty'],
            mode='lines+markers',
            name=cat.replace('_', ' ').title(),
            line=dict(color=colors[i % len(colors)], width=2),
            marker=dict(size=5),
            hovertemplate='<b>%{x}</b><br>%{fullData.name}: %{y:,.0f} units<extra></extra>'
        ))

    fig.update_layout(
        **PLOTLY_TEMPLATE,
        height=400,
        xaxis=dict(**AXIS_STYLE, title="Month"),
        yaxis=dict(**AXIS_STYLE, title="Units Sold"),
        title=dict(text="Top Categories — Monthly Sales Trend", font=dict(color='#c4b5fd', size=14)),
        legend=dict(
            orientation='h', yanchor='bottom', y=-0.35, xanchor='center', x=0.5,
            font=dict(size=10), bgcolor='rgba(0,0,0,0)'
        ),
    )
    return fig


def create_weekday_heatmap(df):
    df_copy = df.copy()
    df_copy['dow'] = df_copy['order_date'].dt.day_name()
    df_copy['hour_month'] = df_copy['order_date'].dt.month

    pivot = df_copy.groupby(['dow', 'hour_month'])['daily_qty'].mean().reset_index()
    pivot_table = pivot.pivot(index='dow', columns='hour_month', values='daily_qty')

    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    pivot_table = pivot_table.reindex(day_order)

    fig = go.Figure(data=go.Heatmap(
        z=pivot_table.values,
        x=[f"Month {c}" for c in pivot_table.columns],
        y=pivot_table.index,
        colorscale=[[0, '#13112b'], [0.5, '#6366f1'], [1, '#f472b6']],
        hovertemplate='<b>%{y}, %{x}</b><br>Avg Units: %{z:.1f}<extra></extra>'
    ))
    fig.update_layout(
        **PLOTLY_TEMPLATE,
        height=320,
        xaxis=AXIS_STYLE, yaxis=AXIS_STYLE,
        title=dict(text="Seasonality Heatmap — Weekday × Month", font=dict(color='#c4b5fd', size=14))
    )
    return fig


def create_product_sparkline(product_df, product_id):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=product_df['order_date'], y=product_df['daily_qty'],
        mode='lines+markers',
        line=dict(color='#818cf8', width=2),
        marker=dict(size=4, color='#c084fc'),
        fill='tozeroy',
        fillcolor='rgba(129,140,248,0.1)',
        hovertemplate='<b>%{x|%b %d, %Y}</b><br>Qty: %{y}<extra></extra>'
    ))
    fig.update_layout(
        **PLOTLY_TEMPLATE,
        height=280,
        xaxis=dict(**AXIS_STYLE, title="Date"),
        yaxis=dict(**AXIS_STYLE, title="Daily Qty"),
        title=dict(text=f"Sales History — {product_id[:16]}…", font=dict(color='#c4b5fd', size=13)),
    )
    return fig


def create_prediction_bar(top_df):
    colors = ['#f59e0b', '#8b5cf6', '#6366f1', '#3b82f6', '#06b6d4']
    # Use display_name if available, otherwise shorten product_id
    if 'display_name' in top_df.columns:
        labels = top_df['display_name'].tolist()
    else:
        labels = [pid[:12] + '…' for pid in top_df['product_id']]

    fig = go.Figure(go.Bar(
        x=top_df['predicted_qty'].values,
        y=labels,
        orientation='h',
        marker=dict(
            color=colors[:len(top_df)],
            line=dict(color='rgba(255,255,255,0.1)', width=1)
        ),
        text=[f"{v:.1f} units" for v in top_df['predicted_qty'].values],
        textposition='outside',
        textfont=dict(color='#e2e8f0', size=11),
        hovertemplate='<b>%{y}</b><br>Predicted: %{x:.2f} units<extra></extra>'
    ))
    fig.update_layout(
        **PLOTLY_TEMPLATE,
        height=300,
        xaxis=dict(**AXIS_STYLE, title="Predicted Units"),
        yaxis=dict(**AXIS_STYLE, autorange='reversed'),
        title=dict(text="🏆 Top 5 Predicted Demand", font=dict(color='#c4b5fd', size=14)),
    )
    return fig


# ─────────────────────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────────────────────
def main():
    # Load everything
    df = load_data()
    lstm_model, bilstm_model, gru_model, feature_scaler, target_scaler = load_models()

    # ── HERO ──
    st.markdown("""
    <div class="hero-header">
        <h1>🧠 Demand Forecasting AI</h1>
        <p>Enterprise-Grade Sales Prediction · LSTM & BiLSTM Neural Networks · Trend Intelligence</p>
    </div>
    """, unsafe_allow_html=True)

    # ── SIDEBAR ──
    with st.sidebar:
        st.markdown("## ⚙️ Control Panel")
        st.markdown("---")

        model_choice = st.radio(
            "🔬 Select AI Model",
            ["LSTM (Unidirectional)", "BiLSTM (Bidirectional)", "GRU (Gated Recurrent)"],
            index=0,
            help="LSTM: classic unidirectional. BiLSTM: reads both forward & backward. GRU: faster, fewer parameters."
        )

        st.markdown("---")
        n_top = st.slider("📊 Top N Products", min_value=3, max_value=20, value=5)

        st.markdown("---")
        st.markdown("### 📅 Dataset Range")
        min_date = df['order_date'].min()
        max_date = df['order_date'].max()
        st.markdown(f"**From:** {min_date.strftime('%b %d, %Y')}")
        st.markdown(f"**To:** {max_date.strftime('%b %d, %Y')}")

        st.markdown("---")
        total_products = df['product_id'].nunique()
        total_records = len(df)
        st.markdown(f"**Products:** {total_products:,}")
        st.markdown(f"**Records:** {total_records:,}")
        st.markdown(f"**Seq Length:** {SEQ_LEN} days")

    # Select the model
    if "LSTM (Uni" in model_choice:
        active_model = lstm_model
        model_label = "LSTM"
    elif "BiLSTM" in model_choice:
        active_model = bilstm_model
        model_label = "BiLSTM"
    else:
        active_model = gru_model
        model_label = "GRU"

    # ── KPI ROW ──
    total_prods = df['product_id'].nunique()
    total_sales = df['daily_qty'].sum()
    total_rev = df['daily_revenue'].sum()
    avg_daily = df.groupby('order_date')['daily_qty'].sum().mean()

    st.markdown(f"""
    <div class="kpi-row">
        <div class="kpi-box">
            <div class="kpi-label">Total Products</div>
            <div class="kpi-value">{total_prods:,}</div>
            <div class="kpi-sub">Unique SKUs in dataset</div>
        </div>
        <div class="kpi-box">
            <div class="kpi-label">Total Units Sold</div>
            <div class="kpi-value">{int(total_sales):,}</div>
            <div class="kpi-sub">Across all time periods</div>
        </div>
        <div class="kpi-box">
            <div class="kpi-label">Total Revenue</div>
            <div class="kpi-value">${total_rev:,.0f}</div>
            <div class="kpi-sub">Cumulative earnings</div>
        </div>
        <div class="kpi-box">
            <div class="kpi-label">Avg Daily Sales</div>
            <div class="kpi-value">{avg_daily:,.1f}</div>
            <div class="kpi-sub">Units per day (mean)</div>
        </div>
        <div class="kpi-box">
            <div class="kpi-label">Active Model</div>
            <div class="kpi-value">{model_label}</div>
            <div class="kpi-sub">PyTorch Neural Network</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── TABS ──
    tab1, tab2, tab3 = st.tabs(["🏆 Top Product Predictions", "📈 Trend Analysis", "🔍 Product Deep Dive"])

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TAB 1 — TOP PRODUCT PREDICTIONS
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    with tab1:
        # ── Date Picker UI ──
        st.markdown('<div class="section-title">📅 Choose a Date to Forecast</div>', unsafe_allow_html=True)

        min_date = df['order_date'].min().date()
        max_date = df['order_date'].max().date()
        # Default: last date in dataset
        default_date = max_date

        dc1, dc2, dc3 = st.columns([1.5, 1, 1.5])
        with dc1:
            selected_date = st.date_input(
                "📆 Prediction Date",
                value=default_date,
                min_value=min_date,
                max_value=max_date + timedelta(days=365),
                help="Pick any date. The AI will use the 30 records before this date as context for each product."
            )
        with dc2:
            st.markdown("<div style='padding-top:1.6rem'></div>", unsafe_allow_html=True)
            run_btn = st.button("🚀 Run Prediction", use_container_width=True, type="primary")
        with dc3:
            st.markdown("""
            <div style='padding-top:1.2rem; font-size:0.78rem; color:#94a3b8; line-height:1.6'>
            🧠 The LSTM uses the <b style='color:#c4b5fd'>30 chronological records before</b>
            the chosen date as its memory window for each product.
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<div class="section-title">🔮 {} Demand Forecasts — Top {} Products</div>'.format(model_label, n_top), unsafe_allow_html=True)

        # Run on button click OR on first load
        if run_btn or 'pred_results' not in st.session_state or \
                st.session_state.get('pred_date') != str(selected_date) or \
                st.session_state.get('pred_model') != model_label:
            with st.spinner(f"🔄 Running {model_label} across all {df['product_id'].nunique():,} products for {selected_date.strftime('%B %d, %Y')}…"):
                top_df = predict_top_products(
                    df, active_model, feature_scaler, target_scaler,
                    target_date=selected_date, n_top=n_top
                )
            st.session_state['pred_results'] = top_df
            st.session_state['pred_date'] = str(selected_date)
            st.session_state['pred_model'] = model_label
        else:
            top_df = st.session_state['pred_results']

        if top_df.empty:
            st.warning(f"⚠️ No products have at least {SEQ_LEN} records before **{selected_date}**. Try a later date.")
        else:
            # ── Results Layout ──
            col_chart, col_cards = st.columns([1.1, 0.9])

            with col_chart:
                fig_bar = create_prediction_bar(top_df)
                st.plotly_chart(fig_bar, use_container_width=True, key="pred_bar")

            with col_cards:
                rank_colors = ['rank-1', 'rank-2', 'rank-3', 'rank-4', 'rank-5']
                for idx, row in enumerate(top_df.itertuples()):
                    rank = idx + 1
                    rc = rank_colors[idx] if idx < 5 else 'rank-5'
                    cat_display = str(row.category).replace('_', ' ').title() if row.category else 'N/A'
                    last_date = getattr(row, 'last_data_date', 'N/A')
                    display_name = getattr(row, 'display_name', row.product_id[:20])
                    st.markdown(f"""
                    <div class="rank-card">
                        <div class="rank-badge {rc}">#{rank}</div>
                        <div class="rank-info">
                            <div class="rank-pid">{display_name}</div>
                            <div class="rank-cat">📦 {cat_display} · 📜 {row.history_len} records · last: {last_date}</div>
                        </div>
                        <div style="text-align:right">
                            <div class="rank-qty">{row.predicted_qty:.1f}</div>
                            <div class="rank-qty-label">predicted units</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            # ── Summary info bar ──
            st.markdown(f"""
            <div style='margin-top:1rem; padding:0.75rem 1rem; background:rgba(99,102,241,0.08);
                border:1px solid rgba(99,102,241,0.2); border-radius:10px;
                font-size:0.8rem; color:#94a3b8;'>
            📌 Showing <b style='color:#c4b5fd'>{len(top_df)}</b> top products predicted for
            <b style='color:#c4b5fd'>{selected_date.strftime("%B %d, %Y")}</b> using
            <b style='color:#c4b5fd'>{model_label}</b> model ·
            Window: last <b style='color:#c4b5fd'>30 chronological records</b> per product
            </div>
            """, unsafe_allow_html=True)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TAB 2 — TREND ANALYSIS
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    with tab2:
        st.markdown('<div class="section-title">📊 Overall Sales Trend</div>', unsafe_allow_html=True)
        daily_df = get_overall_trend(df)
        fig_trend = create_overall_trend_chart(daily_df)
        st.plotly_chart(fig_trend, use_container_width=True, key="overall_trend")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="section-title">🏷️ Category Trends</div>', unsafe_allow_html=True)
            if 'product_category' in df.columns:
                cat_df = get_category_trend(df)
                fig_cat = create_category_chart(cat_df)
                st.plotly_chart(fig_cat, use_container_width=True, key="cat_trend")
            else:
                st.info("Product category column not found.")

        with c2:
            st.markdown('<div class="section-title">🗓️ Seasonality Patterns</div>', unsafe_allow_html=True)
            fig_heat = create_weekday_heatmap(df)
            st.plotly_chart(fig_heat, use_container_width=True, key="heatmap")

        # Monthly aggregates bar
        st.markdown('<div class="section-title">📅 Monthly Sales Breakdown</div>', unsafe_allow_html=True)
        monthly = df.copy()
        monthly['year_month'] = monthly['order_date'].dt.to_period('M').astype(str)
        monthly_agg = monthly.groupby('year_month').agg(
            total_qty=('daily_qty', 'sum'),
            total_revenue=('daily_revenue', 'sum')
        ).reset_index()

        fig_monthly = go.Figure()
        fig_monthly.add_trace(go.Bar(
            x=monthly_agg['year_month'], y=monthly_agg['total_qty'],
            marker_color='rgba(129,140,248,0.7)',
            name='Units', hovertemplate='<b>%{x}</b><br>Units: %{y:,.0f}<extra></extra>'
        ))
        fig_monthly.add_trace(go.Scatter(
            x=monthly_agg['year_month'], y=monthly_agg['total_revenue'],
            mode='lines+markers',
            line=dict(color='#f472b6', width=2),
            marker=dict(size=5),
            name='Revenue ($)',
            yaxis='y2',
            hovertemplate='<b>%{x}</b><br>Revenue: $%{y:,.0f}<extra></extra>'
        ))
        fig_monthly.update_layout(
            **PLOTLY_TEMPLATE,
            height=360,
            xaxis=AXIS_STYLE,
            yaxis=dict(**AXIS_STYLE, title=dict(text="Units Sold")),
            yaxis2=dict(
                overlaying='y', side='right',
                gridcolor='rgba(0,0,0,0)',
                title=dict(text="Revenue ($)", font=dict(color='#f472b6')),
                tickfont=dict(color='#f472b6')
            ),
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.5,
                        bgcolor='rgba(0,0,0,0)')
        )
        st.plotly_chart(fig_monthly, use_container_width=True, key="monthly_bar")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TAB 3 — PRODUCT DEEP DIVE
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    with tab3:
        st.markdown('<div class="section-title">🔍 Individual Product Analysis</div>', unsafe_allow_html=True)

        # Get products with enough history
        product_counts = df.groupby('product_id').size().reset_index(name='count')
        viable = product_counts[product_counts['count'] >= SEQ_LEN]
        product_list = viable['product_id'].tolist()

        # Build display name map for the dropdown
        product_name_map = {}
        for pid in product_list:
            cat = df[df['product_id'] == pid]['product_category'].iloc[-1] if len(df[df['product_id'] == pid]) > 0 else ''
            short_tag = pid[-6:].upper()
            cat_clean = str(cat).replace('_', ' ').title() if cat else 'Product'
            product_name_map[pid] = f"{cat_clean} #{short_tag}"

        selected_pid = st.selectbox(
            "Select a product to analyze",
            product_list,
            format_func=lambda x: f"{product_name_map.get(x, x[:16])} ({viable[viable['product_id']==x]['count'].values[0]} records)"
        )

        if selected_pid:
            prod_df = get_product_history(df, selected_pid)

            # Product info card
            cat = prod_df['product_category'].iloc[-1] if 'product_category' in prod_df.columns else 'N/A'
            weight = prod_df['product_weight_g'].iloc[-1]
            total_sold = prod_df['daily_qty'].sum()
            avg_price_val = prod_df['avg_price'].mean()

            st.markdown(f"""
            <div class="kpi-row">
                <div class="kpi-box">
                    <div class="kpi-label">Category</div>
                    <div class="kpi-value" style="font-size:1.1rem">{str(cat).replace('_',' ').title()}</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">Weight</div>
                    <div class="kpi-value">{weight:,.0f}g</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">Total Sold</div>
                    <div class="kpi-value">{int(total_sold):,}</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">Avg Price</div>
                    <div class="kpi-value">${avg_price_val:,.2f}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Historical chart
            fig_spark = create_product_sparkline(prod_df, selected_pid)
            st.plotly_chart(fig_spark, use_container_width=True, key="product_spark")

            # Single product prediction — all 3 models
            if len(prod_df) >= SEQ_LEN:
                last_seq = prod_df[FEATURES].tail(SEQ_LEN).values.copy()
                last_seq_scaled = feature_scaler.transform(last_seq)
                tensor_input = torch.tensor(last_seq_scaled, dtype=torch.float32).unsqueeze(0)

                with torch.no_grad():
                    lstm_pred  = lstm_model(tensor_input).item()
                    bilstm_pred = bilstm_model(tensor_input).item()
                    gru_pred   = gru_model(tensor_input).item()

                lstm_qty   = max(0, target_scaler.inverse_transform([[lstm_pred]])[0][0])
                bilstm_qty = max(0, target_scaler.inverse_transform([[bilstm_pred]])[0][0])
                gru_qty    = max(0, target_scaler.inverse_transform([[gru_pred]])[0][0])

                st.markdown(f"""
                <div class="kpi-row">
                    <div class="kpi-box" style="border-color: rgba(129,140,248,0.4);">
                        <div class="kpi-label">🧠 LSTM Prediction</div>
                        <div class="kpi-value">{lstm_qty:.2f}</div>
                        <div class="kpi-sub">Next-day predicted units</div>
                    </div>
                    <div class="kpi-box" style="border-color: rgba(192,132,252,0.4);">
                        <div class="kpi-label">🔁 BiLSTM Prediction</div>
                        <div class="kpi-value">{bilstm_qty:.2f}</div>
                        <div class="kpi-sub">Next-day predicted units</div>
                    </div>
                    <div class="kpi-box" style="border-color: rgba(52,211,153,0.4);">
                        <div class="kpi-label">⚡ GRU Prediction</div>
                        <div class="kpi-value">{gru_qty:.2f}</div>
                        <div class="kpi-sub">Next-day predicted units</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.warning(f"This product only has {len(prod_df)} records. Need at least {SEQ_LEN} for prediction.")


if __name__ == "__main__":
    main()
