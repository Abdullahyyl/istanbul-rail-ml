"""Streamlit app: shows model results and anomalies that are stored in PostgreSQL.

Everything on screen is read from the database with SQL (no CSV files).
Run from the project folder:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so "src" can be imported

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sqlalchemy import text

from src.db import get_engine

st.set_page_config(page_title="İstanbul Raylı Sistem", layout="wide")

BLUE = "#257de0"      # actual values
ORANGE = "#f47230"    # predicted values
INK = "#191919"       # anomaly markers (shape, not a new colour)
LOYO_MODEL = "random_forest_leave_one_year_out"
DATA_END = "2024-08-01"  # data after this date is broken at the source

MODEL_LABELS = {
    "baseline_lag_168h": "Baseline (geçen hafta aynı saat)",
    "random_forest": "Random Forest",
    "random_forest_no_pandemic": "Random Forest (pandemisiz eğitim)",
    LOYO_MODEL: "Random Forest (yıl-dışarıda çapraz doğrulama)",
}


@st.cache_resource
def engine():
    return get_engine()


@st.cache_data(ttl=300)
def query(sql, params=None):
    """Run a SQL query and return a DataFrame."""
    return pd.read_sql(text(sql), engine(), params=params or {})


def style(fig, height=380):
    """Quiet grid, thin lines, legend on top."""
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.2)", zeroline=False)
    return fig


st.title("İstanbul Raylı Sistem: Yoğunluk Tahmini ve Anomali Tespiti")
st.caption("Veri: İBB Açık Veri Portalı, saatlik toplu ulaşım (raylı hatlar). "
           "Tüm tablolar ve grafikler PostgreSQL'den okunur.")

runs = query("""SELECT run_id, model_name, mae, rmse, mape, train_seconds,
                       test_start, test_end, created_at
                FROM model_runs ORDER BY run_id""")
if runs.empty:
    st.warning("Henüz model sonucu yok. Önce `python -m src.train` çalıştırın.")
    st.stop()

tab_models, tab_forecast, tab_anomalies = st.tabs(
    ["Model karşılaştırma", "Tahmin grafiği", "Anomaliler"])

# ---------------------------------------------------------------- tab 1
with tab_models:
    st.subheader("Modellerin test performansı")
    show = runs.copy()
    show["Model"] = show["model_name"].map(MODEL_LABELS).fillna(show["model_name"])
    show["Test dönemi"] = show["test_start"].astype(str) + " → " + show["test_end"].astype(str)
    table = show[["run_id", "Model", "mae", "rmse", "mape", "train_seconds", "Test dönemi"]].rename(
        columns={"run_id": "Çalıştırma", "mae": "MAE", "rmse": "RMSE",
                 "mape": "MAPE (%)", "train_seconds": "Eğitim (sn)"})
    st.dataframe(table.round(2), hide_index=True, width="stretch")

    same_test = show[show["model_name"].isin(
        ["baseline_lag_168h", "random_forest", "random_forest_no_pandemic"])]
    if len(same_test) >= 2:
        fig = go.Figure(go.Bar(
            x=same_test["Model"], y=same_test["mae"].round(1), marker_color=BLUE,
            text=same_test["mae"].round(1), textposition="outside"))
        fig.update_layout(title="Ortalama mutlak hata (MAE, yolculuk/saat): düşük daha iyi",
                          showlegend=False)
        fig.update_yaxes(title=None)
        st.plotly_chart(style(fig, 340), width="stretch")
        base = same_test.loc[same_test["model_name"] == "baseline_lag_168h", "mae"]
        rf = same_test.loc[same_test["model_name"] == "random_forest", "mae"]
        if len(base) and len(rf):
            gain = (1 - rf.iloc[0] / base.iloc[0]) * 100
            st.info(f"Random Forest, baseline'a göre hatayı yaklaşık %{gain:.0f} azaltıyor.")
    st.caption("Bu üç model aynı test dönemini (Ocak–Temmuz 2024) tahmin eder. "
               "Yıl-dışarıda modeli 2020–2024'ün tamamını tahmin ettiği için "
               "metrikleri doğrudan karşılaştırılamaz; anomali tespitinde kullanılır.")

# ---------------------------------------------------------------- tab 2
with tab_forecast:
    st.subheader("Gerçek ve tahmin edilen yolculuk sayısı")
    c1, c2 = st.columns(2)
    run_choice = c1.selectbox(
        "Model", runs["run_id"],
        format_func=lambda r: MODEL_LABELS.get(
            runs.loc[runs["run_id"] == r, "model_name"].iloc[0], str(r)),
        index=1 if len(runs) > 1 else 0, key="fc_run")
    lines = query("""SELECT line_id, line_code, line_name FROM lines
                     WHERE line_id IN (SELECT DISTINCT line_id FROM predictions WHERE run_id = :r)
                     ORDER BY line_code""", {"r": int(run_choice)})
    line_choice = c2.selectbox(
        "Hat", lines["line_id"],
        format_func=lambda i: "{} ({})".format(
            lines.loc[lines["line_id"] == i, "line_code"].iloc[0],
            lines.loc[lines["line_id"] == i, "line_name"].iloc[0]),
        key="fc_line")

    bounds = query("SELECT min(ride_date) lo, max(ride_date) hi FROM predictions WHERE run_id = :r",
                   {"r": int(run_choice)}).iloc[0]
    lo, hi = bounds["lo"], bounds["hi"]
    default_start = max(lo, hi - pd.Timedelta(days=6).to_pytimedelta())
    picked = st.date_input("Tarih aralığı", value=(default_start, hi),
                           min_value=lo, max_value=hi, key="fc_dates")
    if len(picked) == 2:
        d0, d1 = picked
        pred = query("""SELECT ride_date, ride_hour, predicted, actual FROM predictions
                        WHERE run_id = :r AND line_id = :l AND ride_date BETWEEN :a AND :b
                        ORDER BY ride_date, ride_hour""",
                     {"r": int(run_choice), "l": int(line_choice), "a": d0, "b": d1})
        anom = query("""SELECT ride_date, ride_hour, actual, score, severity, note FROM anomalies
                        WHERE run_id = :r AND line_id = :l AND ride_date BETWEEN :a AND :b""",
                     {"r": int(run_choice), "l": int(line_choice), "a": d0, "b": d1})
        pred["ts"] = pd.to_datetime(pred["ride_date"]) + pd.to_timedelta(pred["ride_hour"], unit="h")
        anom["ts"] = pd.to_datetime(anom["ride_date"]) + pd.to_timedelta(anom["ride_hour"], unit="h")

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pred["ts"], y=pred["actual"], name="Gerçek",
                                 mode="lines", line=dict(color=BLUE, width=2)))
        fig.add_trace(go.Scatter(x=pred["ts"], y=pred["predicted"].round(0), name="Tahmin",
                                 mode="lines", line=dict(color=ORANGE, width=2)))
        if not anom.empty:
            fig.add_trace(go.Scatter(
                x=anom["ts"], y=anom["actual"], name="Anomali", mode="markers",
                marker=dict(symbol="diamond", size=10, color=INK,
                            line=dict(color="white", width=2)),
                text=anom["note"], hovertemplate="%{text} (z=%{customdata:.1f})<extra></extra>",
                customdata=anom["score"]))
        fig.update_yaxes(title="Yolculuk sayısı (saatlik)")
        st.plotly_chart(style(fig, 420), width="stretch")
        if pred.empty:
            st.warning("Bu hat ve tarih aralığı için tahmin yok.")
        else:
            mae = (pred["actual"] - pred["predicted"]).abs().mean()
            st.caption(f"Seçilen aralıkta ortalama mutlak hata: {mae:,.0f} yolculuk/saat. "
                       "Anomali işaretleri yalnızca yıl-dışarıda modelinde bulunur.")

# ---------------------------------------------------------------- tab 3
with tab_anomalies:
    st.subheader("Tespit edilen anomaliler")
    anom_runs = query("SELECT DISTINCT run_id FROM anomalies")
    if anom_runs.empty:
        st.warning("Henüz anomali yok. Önce `python -m src.detect_anomalies` çalıştırın.")
    else:
        run_id = int(anom_runs["run_id"].max())
        all_lines = query("""SELECT line_id, line_code FROM lines
                             WHERE line_id IN (SELECT DISTINCT line_id FROM anomalies)
                             ORDER BY line_code""")
        f1, f2, f3 = st.columns([2, 2, 1])
        sel_lines = f1.multiselect("Hat", all_lines["line_code"].tolist(),
                                   placeholder="Tüm hatlar")
        sel_sev = f2.multiselect("Ciddiyet", ["high", "medium", "low"],
                                 default=["high", "medium"])
        sel_year = f3.selectbox("Yıl", ["Tümü", 2020, 2021, 2022, 2023, 2024])

        where, params = ["a.run_id = :r"], {"r": run_id}
        if sel_lines:
            where.append("l.line_code = ANY(:codes)")
            params["codes"] = sel_lines
        if sel_sev:
            where.append("a.severity = ANY(:sev)")
            params["sev"] = sel_sev
        if sel_year != "Tümü":
            where.append("extract(year FROM a.ride_date) = :yr")
            params["yr"] = sel_year
        found = query(f"""SELECT a.ride_date, a.ride_hour, l.line_code, a.actual,
                                 round(a.predicted) AS predicted, round(a.score, 1) AS score,
                                 a.severity, a.note
                          FROM anomalies a JOIN lines l USING (line_id)
                          WHERE {' AND '.join(where)}""", params)

        if found.empty:
            st.info("Bu filtreyle anomali bulunamadı.")
        else:
            per_day = found.groupby("ride_date").size().sort_values(ascending=False)
            k1, k2, k3 = st.columns(3)
            k1.metric("Anomalili saat", f"{len(found):,}")
            k2.metric("Anomalili gün", f"{per_day.size:,}")
            k3.metric("En çok anomalili gün", str(per_day.index[0]), f"{per_day.iloc[0]} saat",
                      delta_color="off")

            daily = query("""SELECT ride_date, sum(passages) AS total FROM ridership
                             WHERE ride_date < :end GROUP BY ride_date ORDER BY ride_date""",
                          {"end": DATA_END})
            daily["ride_date"] = pd.to_datetime(daily["ride_date"])
            counts = found.assign(ride_date=pd.to_datetime(found["ride_date"])) \
                          .groupby("ride_date").size().rename("n").reset_index()

            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                                row_heights=[0.62, 0.38])
            fig.add_trace(go.Scatter(x=daily["ride_date"], y=daily["total"], name="Günlük toplam yolculuk",
                                     mode="lines", line=dict(color=BLUE, width=2)), row=1, col=1)
            fig.add_trace(go.Bar(x=counts["ride_date"], y=counts["n"], name="Anomalili saat sayısı",
                                 marker_color=INK), row=2, col=1)
            fig.update_yaxes(title="Yolculuk", row=1, col=1)
            fig.update_yaxes(title="Anomalili saat", row=2, col=1)
            st.plotly_chart(style(fig, 520), width="stretch")
            st.caption("Üst grafik tüm raylı hatların günlük toplamı, alt grafik o gün kaç hat-saatin "
                       "anomali sayıldığı. 2020 başındaki düşüş pandemi başlangıcıdır.")

            st.markdown("**En büyük sapmalar**")
            top = found.reindex(found["score"].abs().sort_values(ascending=False).index).head(200)
            st.dataframe(top.rename(columns={
                "ride_date": "Tarih", "ride_hour": "Saat", "line_code": "Hat", "actual": "Gerçek",
                "predicted": "Tahmin", "score": "Skor (z)", "severity": "Ciddiyet", "note": "Not"}),
                hide_index=True, width="stretch")

st.divider()
st.caption("Not: İBB verisi Ağustos 2024'ten sonra eksiktir; bu yüzden analiz Temmuz 2024'te biter.")
