import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")

from data_generator import load_all_data

# ── PAGE CONFIG ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Golf Revenue Intelligence",
    page_icon="⛳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── THEME ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* Background */
  .stApp { background-color: #F0F4F0; }
  section[data-testid="stSidebar"] { background-color: #1B3A2D; }
  section[data-testid="stSidebar"] * { color: #E8F0E8 !important; }
  section[data-testid="stSidebar"] .stSelectbox label,
  section[data-testid="stSidebar"] .stMultiSelect label { color: #A8D5A2 !important; }

  /* KPI cards */
  .kpi-card {
    background: white;
    border-radius: 12px;
    padding: 20px 24px;
    border-left: 5px solid #2E7D32;
    box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    margin-bottom: 8px;
  }
  .kpi-label { font-size: 11px; font-weight: 700; color: #666; text-transform: uppercase; letter-spacing: 1px; }
  .kpi-value { font-size: 28px; font-weight: 800; color: #1B3A2D; line-height: 1.2; }
  .kpi-delta { font-size: 12px; margin-top: 4px; }
  .kpi-pos { color: #2E7D32; } .kpi-neg { color: #C62828; }

  /* Section titles */
  .sec-title {
    font-size: 20px; font-weight: 800; color: #1B3A2D;
    border-bottom: 3px solid #4CAF50; padding-bottom: 6px;
    margin: 28px 0 18px 0;
  }
  .insight-box {
    background: #E8F5E9; border-left: 4px solid #4CAF50;
    padding: 14px 18px; border-radius: 8px;
    font-size: 13px; color: #1B3A2D; margin-bottom: 12px;
  }
  .alert-box {
    background: #FFF8E1; border-left: 4px solid #FF8F00;
    padding: 14px 18px; border-radius: 8px;
    font-size: 13px; color: #3E2723; margin-bottom: 12px;
  }
  .danger-box {
    background: #FFEBEE; border-left: 4px solid #C62828;
    padding: 14px 18px; border-radius: 8px;
    font-size: 13px; color: #B71C1C; margin-bottom: 12px;
  }
  div[data-testid="stMetricValue"] { font-size: 28px !important; }
  .stTabs [data-baseweb="tab"] { font-size: 14px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ── LOAD DATA ──────────────────────────────────────────────────────────────────
@st.cache_data
def get_data():
    return load_all_data()

bookings, players, competitors = get_data()

# ── SIDEBAR ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⛳ Golf Revenue Intelligence")
    st.markdown("---")
    st.markdown("**🏌️ Costa del Sol Golf Club**")
    st.markdown("Málaga, Spain")
    st.markdown("---")

    st.markdown("### Filters")
    years = sorted(bookings["date"].dt.year.unique())
    selected_year = st.selectbox("Year", years, index=len(years)-1)

    months_map = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                  7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
    selected_months = st.multiselect(
        "Months", options=list(months_map.values()),
        default=list(months_map.values())
    )
    selected_month_nums = [k for k, v in months_map.items() if v in selected_months]

    day_types = st.multiselect(
        "Day Type", ["Weekday", "Weekend", "Holiday"],
        default=["Weekday", "Weekend", "Holiday"]
    )

    st.markdown("---")
    st.markdown("### Navigation")
    section = st.radio("Section", [
        "📊 Executive Dashboard",
        "💰 Revenue Analysis",
        "🎯 Dynamic Pricing",
        "📈 Demand Forecast",
        "👥 Player Intelligence",
        "🏆 Competitor Benchmark",
        "📋 Weekly Report"
    ], label_visibility="collapsed")

# ── FILTER DATA ────────────────────────────────────────────────────────────────
mask = (
    (bookings["date"].dt.year == selected_year) &
    (bookings["month"].isin(selected_month_nums)) &
    (bookings["day_type"].isin(day_types))
)
df = bookings[mask].copy()

prev_mask = (
    (bookings["date"].dt.year == selected_year - 1) &
    (bookings["month"].isin(selected_month_nums)) &
    (bookings["day_type"].isin(day_types))
)
df_prev = bookings[prev_mask].copy()

# ── HELPERS ────────────────────────────────────────────────────────────────────
def delta_str(curr, prev, fmt="€{:,.0f}", pct=False):
    if prev == 0:
        return ""
    change = (curr - prev) / prev * 100
    sign = "▲" if change >= 0 else "▼"
    cls = "kpi-pos" if change >= 0 else "kpi-neg"
    return f'<span class="{cls}">{sign} {abs(change):.1f}% vs prev year</span>'

def kpi(label, value, prev_value=None, fmt="€{:,.0f}", suffix=""):
    v_str = fmt.format(value) + suffix if "{" in fmt else f"{value}{suffix}"
    d_str = delta_str(value, prev_value) if prev_value is not None else ""
    st.markdown(f"""
    <div class="kpi-card">
      <div class="kpi-label">{label}</div>
      <div class="kpi-value">{v_str}</div>
      <div class="kpi-delta">{d_str}</div>
    </div>""", unsafe_allow_html=True)

GREEN = "#2E7D32"
LIGHT_GREEN = "#4CAF50"
GOLD = "#F9A825"
RED = "#C62828"
TEAL = "#00695C"
BG = "#F0F4F0"

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — EXECUTIVE DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if section == "📊 Executive Dashboard":
    st.markdown('<div class="sec-title">📊 Executive Dashboard</div>', unsafe_allow_html=True)

    total_rev = df["total_revenue"].sum()
    prev_rev = df_prev["total_revenue"].sum()
    total_rounds = len(df)
    prev_rounds = len(df_prev)
    rev_per_round = total_rev / total_rounds if total_rounds else 0
    prev_rpr = prev_rev / prev_rounds if prev_rounds else 0
    members_pct = df["is_member"].mean() * 100
    occupancy = total_rounds / (21 * len(df["date"].dt.date.unique())) * 100

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi("Total Revenue", total_rev, prev_rev, "€{:,.0f}")
    with c2: kpi("Total Rounds", total_rounds, prev_rounds, "{:,.0f}", " rounds")
    with c3: kpi("Revenue per Round", rev_per_round, prev_rpr, "€{:.2f}")
    with c4: kpi("Avg Tee Sheet Occupancy", occupancy, fmt="{:.1f}", suffix="%")

    st.markdown("")

    # Revenue trend
    monthly = df.groupby(["month", "month_name"])["total_revenue"].sum().reset_index()
    monthly = monthly.sort_values("month")

    if not df_prev.empty:
        monthly_prev = df_prev.groupby(["month", "month_name"])["total_revenue"].sum().reset_index()
        monthly_prev = monthly_prev.sort_values("month")
    else:
        monthly_prev = None

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=monthly["month_name"], y=monthly["total_revenue"],
        name=str(selected_year), marker_color=LIGHT_GREEN, opacity=0.85
    ))
    if monthly_prev is not None and not monthly_prev.empty:
        fig.add_trace(go.Scatter(
            x=monthly_prev["month_name"], y=monthly_prev["total_revenue"],
            name=str(selected_year - 1), mode="lines+markers",
            line=dict(color=GOLD, width=2, dash="dash"),
            marker=dict(size=6)
        ))
    fig.update_layout(
        title="Monthly Revenue vs Previous Year",
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Arial"), height=320,
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=10, r=10, t=40, b=10)
    )
    fig.update_yaxes(tickprefix="€", gridcolor="#E0E0E0")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.plotly_chart(fig, width='stretch')
    with col2:
        st.markdown('<div class="sec-title" style="font-size:15px">Revenue Mix</div>', unsafe_allow_html=True)
        green_fee = df["green_fee_total"].sum()
        extras = df["extras_revenue"].sum()
        fig2 = go.Figure(go.Pie(
            labels=["Green Fees", "Extras (Buggy, F&B)"],
            values=[green_fee, extras],
            hole=0.55,
            marker_colors=[LIGHT_GREEN, GOLD]
        ))
        fig2.update_layout(
            height=280, margin=dict(l=0, r=0, t=10, b=10),
            plot_bgcolor="white", paper_bgcolor="white",
            showlegend=True, legend=dict(orientation="h")
        )
        st.plotly_chart(fig2, width='stretch')

    # Day-of-week heatmap
    st.markdown('<div class="sec-title">Revenue Heatmap — Day × Time</div>', unsafe_allow_html=True)
    pivot = df.pivot_table(
        index="week_day", columns="time_slot",
        values="total_revenue", aggfunc="mean"
    ).fillna(0)
    day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    pivot = pivot.reindex([d for d in day_order if d in pivot.index])

    fig3 = px.imshow(
        pivot, color_continuous_scale="Greens",
        labels=dict(x="Time Slot", y="Day", color="Avg Revenue (€)"),
        title="Average Revenue per Round by Day & Time Slot"
    )
    fig3.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10),
                       paper_bgcolor="white", plot_bgcolor="white")
    st.plotly_chart(fig3, width='stretch')

    # Key insights
    best_day = df.groupby("week_day")["total_revenue"].mean().idxmax()
    best_slot = df.groupby("time_slot")["total_revenue"].mean().idxmax()
    worst_slot = df.groupby("time_slot")["total_revenue"].mean().idxmin()
    top_nationality = df.groupby("nationality")["total_revenue"].sum().idxmax()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f'<div class="insight-box">✅ <b>Best performing day:</b> {best_day} — highest average revenue per round.<br>✅ <b>Peak time slot:</b> {best_slot} — prioritise tee sheet fills here first.</div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="alert-box">⚠️ <b>Lowest-yield slot:</b> {worst_slot} — consider dynamic discounts to drive volume.<br>⚠️ <b>Top spending nationality:</b> {top_nationality} — ensure multilingual booking experience.</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — REVENUE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif section == "💰 Revenue Analysis":
    st.markdown('<div class="sec-title">💰 Revenue Analysis</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["By Season", "By Day Type", "By Nationality", "By Referral Source"])

    with tab1:
        season_rev = df.groupby("season").agg(
            total_revenue=("total_revenue", "sum"),
            rounds=("booking_id", "count"),
            avg_fee=("green_fee_per_person", "mean")
        ).reset_index()
        season_order = ["Spring", "Summer", "Autumn", "Winter"]
        season_rev["season"] = pd.Categorical(season_rev["season"], categories=season_order, ordered=True)
        season_rev = season_rev.sort_values("season")

        fig = px.bar(season_rev, x="season", y="total_revenue",
                     color="season", text="rounds",
                     color_discrete_sequence=[LIGHT_GREEN, GOLD, TEAL, "#78909C"],
                     title="Total Revenue & Rounds by Season",
                     labels={"total_revenue": "Revenue (€)", "season": ""})
        fig.update_traces(texttemplate="%{text} rounds", textposition="outside")
        fig.update_layout(showlegend=False, plot_bgcolor="white", paper_bgcolor="white",
                          height=360, margin=dict(t=40))
        fig.update_yaxes(tickprefix="€", gridcolor="#E0E0E0")
        st.plotly_chart(fig, width='stretch')

        best_season = season_rev.loc[season_rev["total_revenue"].idxmax(), "season"]
        worst_season = season_rev.loc[season_rev["total_revenue"].idxmin(), "season"]
        diff = season_rev["total_revenue"].max() - season_rev["total_revenue"].min()
        st.markdown(f'<div class="insight-box">✅ <b>{best_season}</b> is your peak season — maximise green fees and tee sheet availability. <b>{worst_season}</b> underperforms by €{diff:,.0f} — ideal period for member promotions and off-peak packages.</div>', unsafe_allow_html=True)

    with tab2:
        dt_rev = df.groupby("day_type").agg(
            total_revenue=("total_revenue", "sum"),
            rounds=("booking_id", "count"),
            avg_fee=("green_fee_per_person", "mean")
        ).reset_index()
        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(dt_rev, x="day_type", y="total_revenue",
                         color="day_type", text_auto=".2s",
                         color_discrete_sequence=[LIGHT_GREEN, GOLD, TEAL],
                         title="Revenue by Day Type",
                         labels={"total_revenue": "Revenue (€)", "day_type": ""})
            fig.update_layout(showlegend=False, plot_bgcolor="white",
                               paper_bgcolor="white", height=320)
            fig.update_yaxes(tickprefix="€", gridcolor="#E0E0E0")
            st.plotly_chart(fig, width='stretch')
        with c2:
            fig2 = px.bar(dt_rev, x="day_type", y="avg_fee",
                          color="day_type", text_auto=".1f",
                          color_discrete_sequence=[LIGHT_GREEN, GOLD, TEAL],
                          title="Average Green Fee by Day Type",
                          labels={"avg_fee": "Avg Green Fee (€)", "day_type": ""})
            fig2.update_layout(showlegend=False, plot_bgcolor="white",
                                paper_bgcolor="white", height=320)
            fig2.update_yaxes(tickprefix="€", gridcolor="#E0E0E0")
            st.plotly_chart(fig2, width='stretch')

        wkd = dt_rev[dt_rev["day_type"]=="Weekday"]["avg_fee"].values
        wke = dt_rev[dt_rev["day_type"]=="Weekend"]["avg_fee"].values
        if len(wkd) and len(wke):
            premium = (wke[0] - wkd[0]) / wkd[0] * 100
            st.markdown(f'<div class="insight-box">✅ Weekend green fees carry a <b>{premium:.1f}% premium</b> over weekdays. Consider loyalty programmes to shift members to off-peak weekday slots, freeing premium slots for higher-paying visitors.</div>', unsafe_allow_html=True)

    with tab3:
        nat_rev = df.groupby("nationality").agg(
            total_revenue=("total_revenue", "sum"),
            rounds=("booking_id", "count"),
            avg_fee=("green_fee_per_person", "mean")
        ).reset_index().sort_values("total_revenue", ascending=False)

        fig = px.bar(nat_rev, x="nationality", y="total_revenue",
                     color="avg_fee", text="rounds",
                     color_continuous_scale="Greens",
                     title="Revenue & Rounds by Nationality",
                     labels={"total_revenue": "Revenue (€)", "nationality": ""})
        fig.update_traces(texttemplate="%{text} rounds", textposition="outside")
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="white",
                           height=360, margin=dict(t=40))
        fig.update_yaxes(tickprefix="€", gridcolor="#E0E0E0")
        st.plotly_chart(fig, width='stretch')

        top2 = nat_rev.head(2)["nationality"].tolist()
        st.markdown(f'<div class="insight-box">✅ <b>{top2[0]}</b> and <b>{top2[1]}</b> are your top revenue nationalities. Ensure your website, booking engine and on-course communication supports their languages. Consider targeted campaigns via tour operators in those markets.</div>', unsafe_allow_html=True)

    with tab4:
        ref_rev = df.groupby("referral_source").agg(
            total_revenue=("total_revenue", "sum"),
            rounds=("booking_id", "count")
        ).reset_index().sort_values("total_revenue", ascending=False)
        ref_rev["revenue_per_round"] = ref_rev["total_revenue"] / ref_rev["rounds"]

        fig = make_subplots(rows=1, cols=2,
            subplot_titles=("Total Revenue by Source", "Revenue per Round by Source"))
        fig.add_trace(go.Bar(
            x=ref_rev["referral_source"], y=ref_rev["total_revenue"],
            marker_color=LIGHT_GREEN, name="Total Rev"
        ), 1, 1)
        fig.add_trace(go.Bar(
            x=ref_rev["referral_source"], y=ref_rev["revenue_per_round"],
            marker_color=GOLD, name="Rev / Round"
        ), 1, 2)
        fig.update_layout(showlegend=False, plot_bgcolor="white",
                           paper_bgcolor="white", height=360)
        fig.update_yaxes(tickprefix="€", gridcolor="#E0E0E0")
        st.plotly_chart(fig, width='stretch')

        best_rpr = ref_rev.loc[ref_rev["revenue_per_round"].idxmax(), "referral_source"]
        st.markdown(f'<div class="insight-box">✅ <b>{best_rpr}</b> delivers the highest revenue per round — prioritise investment in this channel over volume-driven, lower-value sources.</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — DYNAMIC PRICING
# ══════════════════════════════════════════════════════════════════════════════
elif section == "🎯 Dynamic Pricing":
    st.markdown('<div class="sec-title">🎯 Dynamic Pricing Recommendations</div>', unsafe_allow_html=True)
    st.markdown("Set the right green fee for every slot based on demand signals — just like airlines price seats.")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("#### Pricing Simulator")
        day_input = st.selectbox("Day of week", ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
        time_input = st.selectbox("Time slot", ["07:00","08:00","09:00","10:00","11:00","12:00","13:00","14:00","15:00","16:00","17:00"])
        month_input = st.selectbox("Month", list(months_map.values()))
        weather_input = st.selectbox("Weather forecast", ["Sunny","Partly Cloudy","Overcast","Light Rain","Strong Wind"])
        is_weekend = day_input in ["Saturday", "Sunday"]

    month_num = [k for k, v in months_map.items() if v == month_input][0]
    weather_factor = {"Sunny":1.20,"Partly Cloudy":1.05,"Overcast":0.90,"Light Rain":0.50,"Strong Wind":0.40}[weather_input]
    season_factor = {1:0.75,2:0.80,3:1.05,4:1.20,5:1.15,6:0.90,7:0.70,8:0.65,9:1.10,10:1.25,11:1.10,12:0.85}[month_num]
    hour = int(time_input.split(":")[0])
    time_factor = 1.15 if 9 <= hour <= 12 else (0.88 if hour >= 15 else 1.0)
    base = 95 if is_weekend else 65
    recommended = round(base * season_factor * weather_factor * time_factor, 2)
    current_avg = df[(df["week_day"]==day_input)]["green_fee_per_person"].mean() if len(df[df["week_day"]==day_input]) > 0 else base
    uplift = ((recommended - current_avg) / current_avg * 100) if current_avg else 0

    with col2:
        st.markdown("#### Recommendation")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"""<div class="kpi-card">
              <div class="kpi-label">Recommended Green Fee</div>
              <div class="kpi-value">€{recommended:.2f}</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""<div class="kpi-card">
              <div class="kpi-label">Current Avg (this day)</div>
              <div class="kpi-value">€{current_avg:.2f}</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            css = "kpi-pos" if uplift >= 0 else "kpi-neg"
            st.markdown(f"""<div class="kpi-card">
              <div class="kpi-label">Potential Uplift</div>
              <div class="kpi-value"><span class="{css}">{uplift:+.1f}%</span></div>
            </div>""", unsafe_allow_html=True)

        factors = {"Base price": base, "Season factor": base*season_factor,
                   "Weather factor": base*season_factor*weather_factor,
                   "Peak time factor": recommended}
        fig = go.Figure(go.Funnel(
            y=list(factors.keys()), x=list(factors.values()),
            textinfo="value+percent initial",
            marker={"color": [LIGHT_GREEN, TEAL, GOLD, GREEN]}
        ))
        fig.update_layout(title="Price Build-up Waterfall", height=300,
                           paper_bgcolor="white", plot_bgcolor="white",
                           margin=dict(t=40, l=10, r=10))
        st.plotly_chart(fig, width='stretch')

    # Pricing grid — full week
    st.markdown('<div class="sec-title">Weekly Pricing Grid</div>', unsafe_allow_html=True)
    days = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    slots = ["07:00","08:00","09:00","10:00","11:00","12:00","13:00","14:00","15:00","16:00","17:00"]
    s_factor = season_factor
    w_factor = weather_factor

    grid = []
    for d in days:
        row = []
        is_we = d in ["Saturday","Sunday"]
        bp = 95 if is_we else 65
        for s in slots:
            h = int(s.split(":")[0])
            tf = 1.15 if 9 <= h <= 12 else (0.88 if h >= 15 else 1.0)
            row.append(round(bp * s_factor * w_factor * tf, 1))
        grid.append(row)

    grid_df = pd.DataFrame(grid, index=days, columns=slots)
    fig = px.imshow(grid_df, color_continuous_scale="Greens",
                    title=f"Recommended Green Fee Grid — {month_input} ({weather_input})",
                    labels=dict(x="Time Slot", y="Day", color="Fee (€)"),
                    text_auto=".0f")
    fig.update_layout(height=380, paper_bgcolor="white", plot_bgcolor="white",
                       margin=dict(t=40))
    fig.update_coloraxes(colorbar_tickprefix="€")
    st.plotly_chart(fig, width='stretch')

    st.markdown(f'<div class="insight-box">✅ Peak window (Sat-Sun, 09:00–12:00) in <b>{month_input}</b> supports fees up to <b>€{grid_df.loc["Saturday","10:00"]:.0f}</b>. Off-peak (Mon-Wed, 14:00–17:00) benefits from promotional pricing around <b>€{grid_df.loc["Monday","16:00"]:.0f}</b> to drive volume without cannibalising premium slots.</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — DEMAND FORECAST
# ══════════════════════════════════════════════════════════════════════════════
elif section == "📈 Demand Forecast":
    st.markdown('<div class="sec-title">📈 Demand Forecast — Next 30 Days</div>', unsafe_allow_html=True)

    daily = bookings.groupby("date").agg(
        rounds=("booking_id", "count"),
        revenue=("total_revenue", "sum")
    ).reset_index()
    daily["dayofweek"] = daily["date"].dt.dayofweek
    daily["month"] = daily["date"].dt.month
    daily["is_weekend"] = (daily["dayofweek"] >= 5).astype(int)
    daily["lag7"] = daily["rounds"].shift(7)
    daily["lag14"] = daily["rounds"].shift(14)
    daily["rolling7"] = daily["rounds"].rolling(7).mean()
    daily = daily.dropna()

    features = ["dayofweek", "month", "is_weekend", "lag7", "lag14", "rolling7"]
    X = daily[features]
    y_rounds = daily["rounds"]
    y_revenue = daily["revenue"]

    X_train, X_test, y_train, y_test = train_test_split(X, y_rounds, test_size=0.2, shuffle=False)
    model = GradientBoostingRegressor(n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Forecast next 30 days
    last_date = daily["date"].max()
    future_dates = [last_date + pd.Timedelta(days=i+1) for i in range(30)]
    last_vals = daily["rounds"].values[-14:]
    forecast = []

    for i, fd in enumerate(future_dates):
        lag7 = last_vals[-7] if len(last_vals) >= 7 else last_vals[0]
        lag14 = last_vals[-14] if len(last_vals) >= 14 else last_vals[0]
        roll7 = np.mean(last_vals[-7:])
        row = pd.DataFrame([[
            fd.dayofweek, fd.month,
            int(fd.dayofweek >= 5), lag7, lag14, roll7
        ]], columns=features)
        pred = max(2, model.predict(row)[0])
        forecast.append(pred)
        last_vals = np.append(last_vals, pred)

    forecast_df = pd.DataFrame({"date": future_dates, "predicted_rounds": forecast})
    forecast_df["day_type"] = forecast_df["date"].dt.dayofweek.apply(
        lambda x: "Weekend" if x >= 5 else "Weekday"
    )
    avg_fee = df["green_fee_per_person"].mean()
    forecast_df["predicted_revenue"] = forecast_df["predicted_rounds"] * avg_fee * 2.8

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""<div class="kpi-card">
          <div class="kpi-label">Forecast Total Rounds (30d)</div>
          <div class="kpi-value">{int(forecast_df['predicted_rounds'].sum()):,}</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="kpi-card">
          <div class="kpi-label">Forecast Revenue (30d)</div>
          <div class="kpi-value">€{forecast_df['predicted_revenue'].sum():,.0f}</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class="kpi-card">
          <div class="kpi-label">Model Accuracy (MAE)</div>
          <div class="kpi-value">±{mae:.1f} rounds</div>
        </div>""", unsafe_allow_html=True)

    fig = go.Figure()
    hist = daily.tail(60)
    fig.add_trace(go.Scatter(
        x=hist["date"], y=hist["rounds"], name="Historical",
        mode="lines", line=dict(color=LIGHT_GREEN, width=2)
    ))
    fig.add_trace(go.Scatter(
        x=forecast_df["date"], y=forecast_df["predicted_rounds"],
        name="Forecast", mode="lines+markers",
        line=dict(color=GOLD, width=2, dash="dot"),
        marker=dict(size=5)
    ))
    upper = forecast_df["predicted_rounds"] * 1.15
    lower = forecast_df["predicted_rounds"] * 0.85
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast_df["date"], forecast_df["date"][::-1]]),
        y=pd.concat([upper, lower[::-1]]),
        fill="toself", fillcolor="rgba(249,168,37,0.15)",
        line=dict(color="rgba(0,0,0,0)"), name="Confidence Band"
    ))
    fig.update_layout(
        title="Daily Rounds — Historical vs 30-Day Forecast",
        plot_bgcolor="white", paper_bgcolor="white",
        height=380, font=dict(family="Arial"),
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=10, r=10, t=50, b=10)
    )
    fig.update_xaxes(gridcolor="#E0E0E0")
    fig.update_yaxes(gridcolor="#E0E0E0", title="Rounds per Day")
    st.plotly_chart(fig, width='stretch')

    # Feature importance
    fi = pd.DataFrame({"feature": features, "importance": model.feature_importances_}).sort_values("importance")
    fig2 = px.bar(fi, x="importance", y="feature", orientation="h",
                   color="importance", color_continuous_scale="Greens",
                   title="What Drives Demand?",
                   labels={"importance": "Importance", "feature": ""})
    fig2.update_layout(plot_bgcolor="white", paper_bgcolor="white",
                        height=280, showlegend=False, margin=dict(t=40))
    st.plotly_chart(fig2, width='stretch')

    top_demand_days = forecast_df.sort_values("predicted_rounds", ascending=False).head(3)["date"].dt.strftime("%A %d %b").tolist()
    st.markdown(f'<div class="insight-box">✅ Highest demand expected: <b>{", ".join(top_demand_days)}</b> — ensure full tee sheet availability and consider surge pricing. Model R² = {r2:.2f}.</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — PLAYER INTELLIGENCE
# ══════════════════════════════════════════════════════════════════════════════
elif section == "👥 Player Intelligence":
    st.markdown('<div class="sec-title">👥 Player Intelligence & Retention</div>', unsafe_allow_html=True)

    player_stats = bookings.groupby("player_id").agg(
        total_rounds=("booking_id", "count"),
        total_spend=("total_revenue", "sum"),
        avg_fee=("green_fee_per_person", "mean"),
        last_visit=("date", "max"),
        first_visit=("date", "min"),
        is_member=("is_member", "first"),
        nationality=("nationality", "first")
    ).reset_index()

    reference_date = bookings["date"].max()
    player_stats["days_since_last_visit"] = (reference_date - player_stats["last_visit"]).dt.days
    player_stats["lifespan_days"] = (player_stats["last_visit"] - player_stats["first_visit"]).dt.days + 1
    player_stats["visit_frequency"] = player_stats["total_rounds"] / (player_stats["lifespan_days"] / 30)

    def churn_risk(row):
        if row["is_member"]:
            threshold = 60
        else:
            threshold = 35
        if row["days_since_last_visit"] > threshold * 2:
            return "High Risk"
        elif row["days_since_last_visit"] > threshold:
            return "Medium Risk"
        else:
            return "Active"

    player_stats["churn_risk"] = player_stats.apply(churn_risk, axis=1)

    risk_counts = player_stats["churn_risk"].value_counts().reset_index()
    risk_counts.columns = ["risk", "count"]

    c1, c2, c3, c4 = st.columns(4)
    active = len(player_stats[player_stats["churn_risk"]=="Active"])
    medium = len(player_stats[player_stats["churn_risk"]=="Medium Risk"])
    high = len(player_stats[player_stats["churn_risk"]=="High Risk"])
    members = len(player_stats[player_stats["is_member"]==True])

    with c1:
        st.markdown(f"""<div class="kpi-card" style="border-left-color:{LIGHT_GREEN}">
          <div class="kpi-label">Active Players</div>
          <div class="kpi-value" style="color:{GREEN}">{active}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="kpi-card" style="border-left-color:#FF8F00">
          <div class="kpi-label">Medium Churn Risk</div>
          <div class="kpi-value" style="color:#E65100">{medium}</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="kpi-card" style="border-left-color:{RED}">
          <div class="kpi-label">High Churn Risk</div>
          <div class="kpi-value" style="color:{RED}">{high}</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="kpi-card">
          <div class="kpi-label">Total Members</div>
          <div class="kpi-value">{members}</div>
        </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.pie(risk_counts, values="count", names="risk",
                     title="Player Retention Overview",
                     color="risk",
                     color_discrete_map={"Active": LIGHT_GREEN,
                                         "Medium Risk": GOLD,
                                         "High Risk": RED},
                     hole=0.5)
        fig.update_layout(height=320, paper_bgcolor="white", plot_bgcolor="white")
        st.plotly_chart(fig, width='stretch')

    with col2:
        fig2 = px.scatter(
            player_stats, x="total_rounds", y="total_spend",
            color="churn_risk", size="avg_fee",
            color_discrete_map={"Active": LIGHT_GREEN, "Medium Risk": GOLD, "High Risk": RED},
            title="Player Value Map",
            labels={"total_rounds": "Total Rounds", "total_spend": "Total Spend (€)"},
            hover_data=["player_id", "nationality", "days_since_last_visit"]
        )
        fig2.update_layout(height=320, paper_bgcolor="white", plot_bgcolor="white",
                            legend=dict(orientation="h"))
        fig2.update_yaxes(tickprefix="€")
        st.plotly_chart(fig2, width='stretch')

    # Top players
    st.markdown("#### Top 10 Players by Lifetime Spend")
    top10 = player_stats.sort_values("total_spend", ascending=False).head(10)[
        ["player_id", "nationality", "is_member", "total_rounds", "total_spend", "days_since_last_visit", "churn_risk"]
    ].copy()
    top10["total_spend"] = top10["total_spend"].apply(lambda x: f"€{x:,.0f}")
    top10["is_member"] = top10["is_member"].apply(lambda x: "✅ Member" if x else "Visitor")
    top10.columns = ["Player ID", "Nationality", "Type", "Rounds", "Total Spend", "Days Since Visit", "Churn Risk"]
    st.dataframe(top10, use_container_width=True, hide_index=True)

    at_risk_spend = player_stats[player_stats["churn_risk"]=="High Risk"]["total_spend"].sum()
    st.markdown(f'<div class="danger-box">🚨 <b>€{at_risk_spend:,.0f}</b> in annual spend is at high churn risk. Send a personalised re-engagement offer to these {high} players — a complimentary round or 20% off their next visit typically recovers 40–60% of at-risk players.</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — COMPETITOR BENCHMARK
# ══════════════════════════════════════════════════════════════════════════════
elif section == "🏆 Competitor Benchmark":
    st.markdown('<div class="sec-title">🏆 Competitor Benchmark</div>', unsafe_allow_html=True)

    competitors["avg_green_fee"] = competitors["avg_green_fee"].astype(float)
    competitors["rounds_per_year"] = competitors["rounds_per_year"].astype(float)
    competitors["members"] = competitors["members"].astype(float)
    competitors["rating"] = competitors["rating"].astype(float)
    competitors["est_annual_revenue"] = competitors["avg_green_fee"] * competitors["rounds_per_year"]
    competitors["revenue_per_member"] = competitors["est_annual_revenue"] / competitors["members"]

    you = competitors[competitors["club"].str.contains("You")]
    others = competitors[~competitors["club"].str.contains("You")]

    col1, col2, col3 = st.columns(3)
    your_fee = float(you["avg_green_fee"].values[0])
    market_avg_fee = float(others["avg_green_fee"].mean())
    your_rounds = float(you["rounds_per_year"].values[0])
    market_avg_rounds = float(others["rounds_per_year"].mean())
    your_rating = float(you["rating"].values[0])
    market_avg_rating = float(others["rating"].mean())

    fee_gap = your_fee - market_avg_fee
    rounds_gap = your_rounds - market_avg_rounds

    with col1:
        cls = "kpi-pos" if fee_gap >= 0 else "kpi-neg"
        sign = "▲" if fee_gap >= 0 else "▼"
        st.markdown(f"""<div class="kpi-card">
          <div class="kpi-label">Your Avg Green Fee vs Market</div>
          <div class="kpi-value">€{your_fee:.0f}</div>
          <div class="kpi-delta"><span class="{cls}">{sign} €{abs(fee_gap):.0f} vs market avg €{market_avg_fee:.0f}</span></div>
        </div>""", unsafe_allow_html=True)
    with col2:
        cls = "kpi-pos" if rounds_gap >= 0 else "kpi-neg"
        sign = "▲" if rounds_gap >= 0 else "▼"
        st.markdown(f"""<div class="kpi-card">
          <div class="kpi-label">Annual Rounds vs Market</div>
          <div class="kpi-value">{your_rounds:,.0f}</div>
          <div class="kpi-delta"><span class="{cls}">{sign} {abs(rounds_gap):,.0f} vs market avg</span></div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class="kpi-card">
          <div class="kpi-label">Your Rating vs Market</div>
          <div class="kpi-value">⭐ {your_rating:.1f}</div>
          <div class="kpi-delta">Market avg: {market_avg_rating:.1f}</div>
        </div>""", unsafe_allow_html=True)

    fig = make_subplots(rows=1, cols=2,
        subplot_titles=("Green Fee Comparison", "Estimated Annual Revenue"))
    colors = [GOLD if "(You)" in c else LIGHT_GREEN for c in competitors["club"]]
    fig.add_trace(go.Bar(
        x=competitors["club"], y=competitors["avg_green_fee"],
        marker_color=colors, name="Green Fee"
    ), 1, 1)
    fig.add_trace(go.Bar(
        x=competitors["club"], y=competitors["est_annual_revenue"],
        marker_color=colors, name="Est. Revenue"
    ), 1, 2)
    fig.update_layout(showlegend=False, plot_bgcolor="white",
                       paper_bgcolor="white", height=380, margin=dict(t=40))
    fig.update_yaxes(tickprefix="€", gridcolor="#E0E0E0")
    fig.update_xaxes(tickangle=-20)
    st.plotly_chart(fig, width='stretch')

    fig2 = px.scatter(competitors,
        x="avg_green_fee", y="rating",
        size="rounds_per_year", color="club",
        title="Price vs Reputation vs Volume",
        labels={"avg_green_fee": "Avg Green Fee (€)", "rating": "Rating (out of 5)"},
        hover_data=["members", "est_annual_revenue"]
    )
    fig2.update_layout(height=360, paper_bgcolor="white", plot_bgcolor="white",
                        legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig2, width='stretch')

    if fee_gap < 0:
        st.markdown(f'<div class="alert-box">⚠️ Your average green fee (€{your_fee:.0f}) is <b>€{abs(fee_gap):.0f} below market average</b>. Selective price increases on peak weekend slots could add €{abs(fee_gap)*your_rounds*0.3:,.0f} in annual revenue without volume loss.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="insight-box">✅ Your green fees are positioned above market average — focus on maintaining quality perception and growing member base to justify the premium.</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — WEEKLY REPORT
# ══════════════════════════════════════════════════════════════════════════════
elif section == "📋 Weekly Report":
    st.markdown('<div class="sec-title">📋 Automated Weekly Management Report</div>', unsafe_allow_html=True)
    st.markdown("AI-generated narrative summary — ready to send to management every Monday morning.")

    last_week = df[df["date"] >= df["date"].max() - pd.Timedelta(days=7)]
    prev_week = df[(df["date"] >= df["date"].max() - pd.Timedelta(days=14)) &
                   (df["date"] < df["date"].max() - pd.Timedelta(days=7))]

    lw_rev = last_week["total_revenue"].sum()
    pw_rev = prev_week["total_revenue"].sum()
    lw_rounds = len(last_week)
    pw_rounds = len(prev_week)
    lw_rpr = lw_rev / lw_rounds if lw_rounds else 0
    pw_rpr = pw_rev / pw_rounds if pw_rounds else 0
    rev_chg = (lw_rev - pw_rev) / pw_rev * 100 if pw_rev else 0
    rounds_chg = (lw_rounds - pw_rounds) / pw_rounds * 100 if pw_rounds else 0
    top_nat = last_week.groupby("nationality")["total_revenue"].sum().idxmax() if len(last_week) else "N/A"
    best_day = last_week.groupby("week_day")["total_revenue"].sum().idxmax() if len(last_week) else "N/A"
    weather_most = last_week["weather"].mode()[0] if len(last_week) else "N/A"
    rev_sign = "▲" if rev_chg >= 0 else "▼"
    rounds_sign = "▲" if rounds_chg >= 0 else "▼"

    report = f"""
---
### ⛳ Costa del Sol Golf Club — Weekly Revenue Report
**Week ending: {df["date"].max().strftime("%d %B %Y")}**
**Prepared by: Golf Revenue Intelligence Platform**

---

#### 📊 KEY FIGURES THIS WEEK

| Metric | This Week | Prev Week | Change |
|--------|-----------|-----------|--------|
| Total Revenue | €{lw_rev:,.0f} | €{pw_rev:,.0f} | {rev_sign} {abs(rev_chg):.1f}% |
| Total Rounds | {lw_rounds} | {pw_rounds} | {rounds_sign} {abs(rounds_chg):.1f}% |
| Revenue per Round | €{lw_rpr:.2f} | €{pw_rpr:.2f} | {"▲" if lw_rpr>pw_rpr else "▼"} {abs((lw_rpr-pw_rpr)/pw_rpr*100):.1f}% |

---

#### 📝 NARRATIVE SUMMARY

This week the club {"outperformed" if rev_chg >= 0 else "underperformed"} the previous week with a revenue {"increase" if rev_chg >= 0 else "decrease"} of **{abs(rev_chg):.1f}%**, generating **€{lw_rev:,.0f}** across **{lw_rounds} rounds**. {"Performance was driven by favourable weather conditions and strong weekend demand." if rev_chg >= 0 else "The shortfall was primarily driven by reduced demand in off-peak slots and weather sensitivity."}

**Top performing day:** {best_day} — concentrate staffing and course maintenance resources on this day.
**Leading nationality this week:** {top_nat} — {"ensure multilingual support and consider targeted promotions in this market." if top_nat != "Spanish" else "maintain Spanish member engagement with loyalty rewards."}
**Dominant weather this week:** {weather_most} — {"conditions supported premium pricing on peak slots." if weather_most in ["Sunny","Partly Cloudy"] else "consider weather-sensitive promotional rates to maintain volume."}

---

#### 🎯 ACTIONS FOR NEXT WEEK

1. {"Maintain current pricing — demand supports current rate card." if rev_chg >= 0 else "Apply 10% promotional discount on weekday afternoon slots to recover volume."}
2. {"Focus on upselling buggy rentals and F&B to high-spending visitor groups." if top_nat != "Spanish" else "Run member referral campaign — each new member generates €{:.0f}/year on average.".format(df[df["is_member"]==True]["total_revenue"].sum()/max(1,df[df["is_member"]==True]["player_id"].nunique()))}
3. {"Review tee sheet gaps on Wednesday and Thursday mornings — prime opportunity for corporate group bookings." if lw_rounds < pw_rounds else "Consider opening an additional early tee time on Saturday to capture overflow demand."}
4. Monitor 7-day weather forecast — adjust pricing grid proactively if rain is expected mid-week.

---
*Report auto-generated by Golf Revenue Intelligence · Powered by ML & NLP*
"""

    st.markdown(report)
    st.markdown('<div class="insight-box">✅ This report is generated automatically every week from your booking data. No manual effort required — ready to copy into an email to management or board.</div>', unsafe_allow_html=True)
