import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import datetime

st.set_page_config(page_title="Bayesian Stock Predictor", page_icon="📈", layout="wide")

st.title("📈 Bayesian Stock Price Predictor")
st.markdown("Uses **Bayesian inference** (Normal-Inverse-Gamma conjugate prior) to estimate return distribution, then runs Monte Carlo simulations for price forecasting.")

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    ticker = st.text_input("Stock Ticker Symbol", value="AAPL").upper().strip()
    years_back = st.slider("Years of Historical Data", min_value=1, max_value=10, value=3)
    forecast_days = st.slider("Forecast Horizon (days)", min_value=30, max_value=365, value=90, step=10)
    n_simulations = st.slider("Monte Carlo Simulations", min_value=200, max_value=5000, value=1000, step=100)
    ci_level = st.selectbox("Confidence Interval", options=[80, 90, 95], index=1)
    run = st.button("Run Prediction", type="primary", use_container_width=True)

# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def load_data(ticker: str, years: int) -> pd.DataFrame:
    end = datetime.date.today()
    start = end - datetime.timedelta(days=int(years * 365.25))
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if df.empty:
        return df
    df.index = pd.to_datetime(df.index)
    return df

# ── Bayesian inference ────────────────────────────────────────────────────────
def bayesian_update(log_returns: np.ndarray):
    """
    Normal-Inverse-Gamma conjugate model for (μ, σ²).

    Prior:  μ | σ² ~ N(μ₀, σ²/κ₀),  σ² ~ InvGamma(α₀, β₀)
    Returns posterior hyperparameters (μ_n, κ_n, α_n, β_n).
    """
    n = len(log_returns)
    x_bar = float(np.mean(log_returns))
    s2 = float(np.var(log_returns, ddof=1)) if n > 1 else 0.0

    # Weakly informative priors centred on zero drift
    mu_0, kappa_0, alpha_0, beta_0 = 0.0, 1.0, 2.0, 1e-4

    kappa_n = kappa_0 + n
    mu_n = (kappa_0 * mu_0 + n * x_bar) / kappa_n
    alpha_n = alpha_0 + n / 2.0
    beta_n = (
        beta_0
        + 0.5 * (n - 1) * s2
        + (kappa_0 * n * (x_bar - mu_0) ** 2) / (2.0 * kappa_n)
    )
    return mu_n, kappa_n, alpha_n, beta_n

# ── Monte Carlo forecast ──────────────────────────────────────────────────────
def monte_carlo(last_price: float, mu_n, kappa_n, alpha_n, beta_n,
                days: int, n_sims: int) -> np.ndarray:
    """Return array of shape (n_sims, days) with simulated price paths."""
    rng = np.random.default_rng()
    paths = np.empty((n_sims, days))

    # Sample σ² from posterior InvGamma, then μ | σ² from posterior Normal
    sigma2 = 1.0 / rng.gamma(shape=alpha_n, scale=1.0 / beta_n, size=n_sims)
    sigma = np.sqrt(sigma2)
    mu = rng.normal(loc=mu_n, scale=sigma / np.sqrt(kappa_n))

    # Vectorised path simulation
    daily_shocks = rng.normal(
        loc=mu[:, None],
        scale=sigma[:, None],
        size=(n_sims, days),
    )
    paths = last_price * np.exp(np.cumsum(daily_shocks, axis=1))
    return paths

# ── Main ──────────────────────────────────────────────────────────────────────
if not run:
    st.info("Configure settings in the sidebar and click **Run Prediction**.")
    st.stop()

with st.spinner(f"Downloading {ticker} data…"):
    df = load_data(ticker, years_back)

if df.empty:
    st.error(f"Could not find data for ticker **{ticker}**. Check the symbol and try again.")
    st.stop()

close = df["Close"].squeeze().dropna()
log_returns = np.log(close / close.shift(1)).dropna().values

if len(log_returns) < 30:
    st.error("Not enough historical data to run Bayesian inference (need ≥ 30 trading days).")
    st.stop()

# Bayesian update
mu_n, kappa_n, alpha_n, beta_n = bayesian_update(log_returns)
posterior_mean_mu = mu_n
posterior_mean_sigma = np.sqrt(beta_n / (alpha_n - 1)) if alpha_n > 1 else np.nan

# Monte Carlo
last_price = float(close.iloc[-1])
paths = monte_carlo(last_price, mu_n, kappa_n, alpha_n, beta_n, forecast_days, n_simulations)

alpha = (100 - ci_level) / 2
lo = np.percentile(paths, alpha, axis=0)
hi = np.percentile(paths, 100 - alpha, axis=0)
median_path = np.median(paths, axis=0)

future_dates = pd.bdate_range(start=close.index[-1] + pd.Timedelta(days=1), periods=forecast_days)

# ── Layout ────────────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("Current Price", f"${last_price:.2f}")
col2.metric("Median Forecast", f"${median_path[-1]:.2f}",
            delta=f"{(median_path[-1]/last_price - 1)*100:+.1f}%")
col3.metric(f"{ci_level}% CI Low", f"${lo[-1]:.2f}")
col4.metric(f"{ci_level}% CI High", f"${hi[-1]:.2f}")

st.divider()

# Chart 1: Price history + forecast
fig = make_subplots(rows=2, cols=1, shared_xaxes=False,
                    subplot_titles=("Price History & Forecast", "Daily Log Returns"),
                    vertical_spacing=0.12, row_heights=[0.65, 0.35])

fig.add_trace(go.Scatter(
    x=close.index, y=close.values,
    name="Historical Price", line=dict(color="#4C9BE8", width=1.5)
), row=1, col=1)

# Plot a random sample of paths in the background
sample_idx = np.random.choice(n_simulations, size=min(200, n_simulations), replace=False)
for i in sample_idx:
    fig.add_trace(go.Scatter(
        x=future_dates, y=paths[i],
        line=dict(color="rgba(255,165,0,0.04)", width=1),
        showlegend=False, hoverinfo="skip"
    ), row=1, col=1)

fig.add_trace(go.Scatter(
    x=np.concatenate([future_dates, future_dates[::-1]]),
    y=np.concatenate([hi, lo[::-1]]),
    fill="toself", fillcolor=f"rgba(255,165,0,0.15)",
    line=dict(color="rgba(255,255,255,0)"),
    name=f"{ci_level}% CI"
), row=1, col=1)

fig.add_trace(go.Scatter(
    x=future_dates, y=median_path,
    name="Median Forecast", line=dict(color="#FF8C00", width=2, dash="dash")
), row=1, col=1)

# Chart 2: Log returns
fig.add_trace(go.Histogram(
    x=log_returns, nbinsx=60,
    name="Log Returns", marker_color="#4C9BE8", opacity=0.7
), row=2, col=1)

fig.update_layout(height=700, template="plotly_dark", legend=dict(orientation="h", y=1.02))
fig.update_xaxes(title_text="Date", row=1, col=1)
fig.update_xaxes(title_text="Daily Log Return", row=2, col=1)
fig.update_yaxes(title_text="Price (USD)", row=1, col=1)
fig.update_yaxes(title_text="Frequency", row=2, col=1)

st.plotly_chart(fig, use_container_width=True)

# ── Bayesian parameter summary ────────────────────────────────────────────────
st.subheader("Bayesian Parameter Estimates")

bcol1, bcol2 = st.columns(2)
with bcol1:
    st.markdown("**Posterior mean daily log-return (μ)**")
    st.code(f"{posterior_mean_mu:.6f}  ({posterior_mean_mu * 252:.4f} annualised)")
with bcol2:
    st.markdown("**Posterior mean daily volatility (σ)**")
    st.code(f"{posterior_mean_sigma:.6f}  ({posterior_mean_sigma * np.sqrt(252):.4f} annualised)")

with st.expander("Model details"):
    st.markdown(f"""
**Model**: Log-returns are modelled as i.i.d. Normal with unknown mean μ and variance σ².

**Prior** (Normal-Inverse-Gamma conjugate):
- μ | σ² ~ N(μ₀=0, σ²/κ₀=1)
- σ² ~ InvGamma(α₀=2, β₀=0.0001)

**Observed data**: {len(log_returns)} trading-day log-returns from {close.index[0].date()} to {close.index[-1].date()}.

**Posterior hyperparameters**:
- μₙ = {mu_n:.6f}, κₙ = {kappa_n:.1f}, αₙ = {alpha_n:.1f}, βₙ = {beta_n:.6f}

**Forecast**: {n_simulations:,} Monte Carlo paths of {forecast_days} trading days.
Each path samples (σ², μ) from the posterior, then simulates a geometric Brownian motion.
""")