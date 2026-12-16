"""Streamlit app: shows model results and anomalies that are stored in PostgreSQL.

Everything on screen is read from the database with SQL (no CSV files).
Run from the project folder:  streamlit run app/streamlit_app.py
"""
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so "src" can be imported

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sqlalchemy import text

from src.db import get_engine

st.set_page_config(page_title="İstanbul Raylı Sistem", page_icon="🚇", layout="wide")

BLUE = "#257de0"      # actual values
ORANGE = "#f47230"    # expected values (line and band)
ALERT = "#e5383b"     # anomalies (always with a diamond shape, never colour alone)
INK = "#1b2330"
Z_LIMIT = 3.0         # same limit as src/detect_anomalies.py
LOYO_MODEL = "random_forest_leave_one_year_out"
DATA_END = "2024-08-01"  # data after this date is broken at the source

MODEL_LABELS = {
    "baseline_lag_168h": "Baseline (geçen hafta aynı saat)",
    "random_forest": "Random Forest",
    "random_forest_no_pandemic": "Random Forest (pandemisiz eğitim)",
    LOYO_MODEL: "Random Forest (yıl-dışarıda, anomali için)",
}
SEVERITY_TR = {"high": "Yüksek", "medium": "Orta", "low": "Düşük"}
SEVERITY_EN = {v: k for k, v in SEVERITY_TR.items()}
SEVERITY_TAG = {"high": "🔴 Yüksek", "medium": "🟠 Orta", "low": "🟡 Düşük"}

# Ready-made stories for the demo: (first day, last day)
PRESETS = {
    "Pandemi başlangıcı (Mart 2020)": (date(2020, 3, 9), date(2020, 3, 22)),
    "Kurban Bayramı 2023": (date(2023, 6, 24), date(2023, 7, 3)),
    "Yılbaşı 2024": (date(2023, 12, 29), date(2024, 1, 4)),
}
CUSTOM = "Özel aralık"

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; max-width: 1280px;}
    [class*="st-key-card"] {
        background: #ffffff; border: 1px solid #e3e8f1; border-radius: 14px;
        box-shadow: 0 1px 3px rgba(20,30,60,.06); padding: .5rem .8rem;
    }
    .topbar {display:flex; justify-content:space-between; align-items:flex-start; gap:1rem;}
    .topbar h1 {font-size: 1.9rem; margin: 0; font-weight: 700; color: #1b2330;}
    .topbar p {margin: .2rem 0 0 0; color: #5d6b82; font-size: .95rem;}
    .chip {display:inline-block; background:#e8f1fc; color:#1b5fb0; border-radius:999px;
           padding:.25rem .7rem; font-size:.8rem; font-weight:600; white-space:nowrap;}
    .kpi {background:#fff; border:1px solid #e3e8f1; border-radius:14px; padding:.9rem 1rem .6rem 1rem;
          box-shadow:0 1px 3px rgba(20,30,60,.06); height:152px; display:flex; flex-direction:column;
          justify-content:space-between;}
    .kpi-label {font-size:.82rem; color:#5d6b82; font-weight:600; letter-spacing:.01em;}
    .kpi-value {font-size:1.85rem; font-weight:700; color:#1b2330; line-height:1.1;}
    .kpi-sub {font-size:.78rem; color:#7a879c;}
    .pill {display:inline-block; border-radius:999px; padding:.1rem .55rem; font-size:.75rem; font-weight:600;}
    .pill.good {background:#e4f6ea; color:#17803d;}
    .pill.alert {background:#fdeaea; color:#b42326;}
    .pill.info {background:#e8f1fc; color:#1b5fb0;}
    .kpi-row {display:flex; align-items:center; gap:.5rem; flex-wrap:wrap;}
    .kpi.compact {height:auto; gap:.2rem; padding-bottom:.8rem;}
    .mb {display:flex; align-items:center; gap:.4rem; font-size:.72rem; color:#5d6b82; margin-top:.2rem;}
    .mb-l {width:92px;} .mb-v {width:34px; text-align:right; font-weight:600; color:#1b2330;}
    .mb-t {flex:1; height:6px; background:#eef1f6; border-radius:3px;}
    .mb-f {display:block; height:6px; border-radius:3px;}
    .chips span {display:inline-block; background:#f0f3f8; color:#41506a; border-radius:6px;
                 padding:.05rem .45rem; margin:0 .25rem .2rem 0; font-size:.72rem; font-weight:600;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def engine():
    return get_engine()


@st.cache_data(ttl=300)
def query(sql, params=None):
    """Run a SQL query and return a DataFrame."""
    return pd.read_sql(text(sql), engine(), params=params or {})


def style(fig, height=380):
    """Quiet grid, thin lines, legend on top, transparent so the white card shows."""
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        font=dict(size=13, color=INK), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=False, linecolor="#c9d1dc")
    fig.update_yaxes(gridcolor="rgba(120,130,150,0.18)", zeroline=False)
    return fig


def sparkline(values, color, width=220, height=34):
    """Small inline SVG trend line for a KPI card."""
    v = [float(x) for x in values]
    if len(v) < 2:
        return ""
    lo, hi = min(v), max(v)
    span = (hi - lo) or 1.0
    pts = [(i * width / (len(v) - 1), height - 3 - (x - lo) / span * (height - 6))
           for i, x in enumerate(v)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = f"0,{height} {line} {width},{height}"
    return (f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
            f'preserveAspectRatio="none"><polygon points="{area}" fill="{color}" fill-opacity="0.13"/>'
            f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linejoin="round" stroke-linecap="round"/></svg>')


def minibars(rows):
    """Tiny horizontal bars for comparing a few numbers: rows = [(label, value, colour)]."""
    top = max(v for _, v, _ in rows)
    return "".join(
        f'<div class="mb"><span class="mb-l">{l}</span><span class="mb-t"><span class="mb-f" '
        f'style="width:{v / top * 100:.0f}%;background:{c}"></span></span><span class="mb-v">{v:,.0f}</span></div>'
        for l, v, c in rows)


def kpi_card(label, value, sub, pill=None, pill_kind="info", spark=None, color=BLUE,
             extra="", compact=False):
    """One KPI card as a single line of HTML (so markdown does not mangle it)."""
    pill_html = f'<span class="pill {pill_kind}">{pill}</span>' if pill else ""
    bottom = sparkline(spark, color) if spark is not None else extra
    cls = "kpi compact" if compact else "kpi"
    return (f'<div class="{cls}"><div><div class="kpi-label">{label}</div>'
            f'<div class="kpi-row"><span class="kpi-value">{value}</span>{pill_html}</div>'
            f'<div class="kpi-sub">{sub}</div></div>{bottom}</div>')


# ------------------------------------------------------------------ header
st.markdown(
    '<div class="topbar"><div><h1>🚇 İstanbul Raylı Sistem</h1>'
    '<p>Saatlik yolculuk tahmini ve olağandışı gün tespiti</p></div>'
    '<div><span class="chip">İBB Açık Veri · PostgreSQL</span></div></div>',
    unsafe_allow_html=True,
)
st.write("")

runs = query("""SELECT run_id, model_name, mae, rmse, mape, train_seconds,
                       test_start, test_end FROM model_runs ORDER BY run_id""")
if runs.empty:
    st.warning("Henüz model sonucu yok. Önce `python -m src.train` çalıştırın.")
    st.stop()

loyo_ids = runs.loc[runs["model_name"] == LOYO_MODEL, "run_id"]
loyo_id = int(loyo_ids.max()) if len(loyo_ids) else None

base_mae = runs.loc[runs["model_name"] == "baseline_lag_168h", "mae"]
rf_mae = runs.loc[runs["model_name"] == "random_forest", "mae"]
gain = (1 - rf_mae.iloc[0] / base_mae.iloc[0]) * 100 if len(base_mae) and len(rf_mae) else None

monthly = query("""SELECT date_trunc('month', ride_date)::date AS m, sum(passages) AS total
                   FROM ridership WHERE ride_date < :e GROUP BY 1 ORDER BY 1""", {"e": DATA_END})
n_lines = int(query("""SELECT count(*) AS n FROM lines
                       WHERE line_id IN (SELECT DISTINCT line_id FROM predictions)""")["n"].iloc[0])
anom_monthly = query("""SELECT date_trunc('month', ride_date)::date AS m, count(*) AS n
                        FROM anomalies WHERE run_id = (SELECT max(run_id) FROM anomalies)
                        GROUP BY 1 ORDER BY 1""")
anom_series = (monthly[["m"]].merge(anom_monthly, on="m", how="left").fillna(0)["n"]
               if not anom_monthly.empty else None)
n_anom = int(anom_monthly["n"].sum()) if not anom_monthly.empty else 0

c1, c2, c3, c4 = st.columns(4)
c1.markdown(kpi_card("Veri dönemi", "55 ay", "Ocak 2020 – Temmuz 2024",
                     spark=monthly["total"], color=BLUE), unsafe_allow_html=True)
top_lines = query("""SELECT l.line_code FROM predictions p JOIN lines l USING (line_id)
                     WHERE p.run_id = :r GROUP BY 1 ORDER BY avg(p.actual) DESC LIMIT 5""",
                  {"r": loyo_id if loyo_id else int(runs["run_id"].max())})["line_code"].tolist()
chips = ('<div class="chips">' + "".join(f"<span>{c}</span>" for c in top_lines)
         + f"<span>+{max(n_lines - len(top_lines), 0)}</span></div>")
bars = (minibars([("Baseline", float(base_mae.iloc[0]), "#b9c3d3"),
                  ("Random Forest", float(rf_mae.iloc[0]), BLUE)])
        if len(base_mae) and len(rf_mae) else "")
c2.markdown(kpi_card("Modellenen hat", f"{n_lines}", "en yoğun hatlar:", extra=chips),
            unsafe_allow_html=True)
c3.markdown(kpi_card("Tahmin hatası", f"{rf_mae.iloc[0]:,.0f}" if len(rf_mae) else "-",
                     "yolculuk/saat (MAE), test: Oca–Tem 2024",
                     pill=f"▼ %{gain:.0f}" if gain is not None else None,
                     pill_kind="good", extra=bars), unsafe_allow_html=True)
c4.markdown(kpi_card("Olağandışı saat", f"{n_anom:,}", "aylık dağılım (pandemi, bayram, yılbaşı)",
                     spark=anom_series, color=ALERT), unsafe_allow_html=True)
st.write("")

tab_forecast, tab_anomalies, tab_models = st.tabs(
    ["📈 Tahmin grafiği", "⚠️ Anomaliler", "📊 Model karşılaştırma"])

# ---------------------------------------------------------------- forecast tab
with tab_forecast:
    options = list(PRESETS) + [CUSTOM]
    top_l, top_r = st.columns([3, 2])
    preset = top_l.segmented_control("Senaryo", options, default=options[0], key="fc_preset")
    preset = preset or options[0]

    # Busiest lines first, so the default line is a big one
    lines = query("""SELECT l.line_id, l.line_code, l.line_name, avg(p.actual) AS avg_actual
                     FROM predictions p JOIN lines l USING (line_id)
                     WHERE p.run_id = :r GROUP BY 1, 2, 3 ORDER BY avg_actual DESC""",
                  {"r": loyo_id if loyo_id else int(runs["run_id"].max())})
    line_choice = top_r.selectbox(
        "Hat", lines["line_id"],
        format_func=lambda i: "{} ({})".format(
            lines.loc[lines["line_id"] == i, "line_code"].iloc[0],
            lines.loc[lines["line_id"] == i, "line_name"].iloc[0]),
        key="fc_line")

    if preset == CUSTOM:
        m1, m2 = st.columns([1, 1])
        run_choice = m1.selectbox(
            "Model", runs["run_id"],
            format_func=lambda r: MODEL_LABELS.get(
                runs.loc[runs["run_id"] == r, "model_name"].iloc[0], str(r)),
            index=len(runs) - 1, key="fc_run")
        bounds = query("SELECT min(ride_date) lo, max(ride_date) hi FROM predictions "
                       "WHERE run_id = :r", {"r": int(run_choice)}).iloc[0]
        lo, hi = bounds["lo"], bounds["hi"]
        start = max(lo, hi - pd.Timedelta(days=6).to_pytimedelta())
        picked = m2.date_input("Tarih aralığı", value=(start, hi),
                               min_value=lo, max_value=hi, key="fc_dates")
        d0, d1 = (picked if len(picked) == 2 else (None, None))
        run_choice = int(run_choice)
    else:
        run_choice = loyo_id
        d0, d1 = PRESETS[preset]

    if run_choice is not None and d0 is not None:
        pred = query("""SELECT ride_date, ride_hour, predicted, actual FROM predictions
                        WHERE run_id = :r AND line_id = :l AND ride_date BETWEEN :a AND :b
                        ORDER BY ride_date, ride_hour""",
                     {"r": run_choice, "l": int(line_choice), "a": d0, "b": d1})
        anom = query("""SELECT ride_date, ride_hour, actual, score, severity, note FROM anomalies
                        WHERE run_id = :r AND line_id = :l AND ride_date BETWEEN :a AND :b""",
                     {"r": run_choice, "l": int(line_choice), "a": d0, "b": d1})
        pred["ts"] = pd.to_datetime(pred["ride_date"]) + pd.to_timedelta(pred["ride_hour"], unit="h")
        anom["ts"] = pd.to_datetime(anom["ride_date"]) + pd.to_timedelta(anom["ride_hour"], unit="h")

        # Expected range = prediction + mean residual +/- Z_LIMIT * std of the residual
        # of this line and hour of day. A point outside the band is an anomaly.
        band = None
        if run_choice == loyo_id and not pred.empty:
            stats = query("""SELECT ride_hour, avg(residual) AS m, stddev(residual) AS sd
                             FROM predictions WHERE run_id = :r AND line_id = :l
                             GROUP BY ride_hour""", {"r": run_choice, "l": int(line_choice)})
            band = pred.merge(stats, on="ride_hour", how="left")
            centre = band["predicted"].astype(float) + band["m"].astype(float)
            band["upper"] = centre + Z_LIMIT * band["sd"].astype(float)
            band["lower"] = (centre - Z_LIMIT * band["sd"].astype(float)).clip(lower=0)

        with st.container(border=True, key="card_fc_chart"):
            fig = go.Figure()
            if band is not None:
                fig.add_trace(go.Scatter(x=band["ts"], y=band["upper"], mode="lines",
                                         line=dict(width=0), hoverinfo="skip", showlegend=False))
                fig.add_trace(go.Scatter(x=band["ts"], y=band["lower"], mode="lines",
                                         line=dict(width=0), fill="tonexty",
                                         fillcolor="rgba(244,114,48,0.15)",
                                         name="Beklenen aralık (±3 sapma)", hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=pred["ts"], y=pred["predicted"].round(0), name="Beklenen (tahmin)",
                                     mode="lines", line=dict(color=ORANGE, width=1.6, dash="dot")))
            fig.add_trace(go.Scatter(x=pred["ts"], y=pred["actual"], name="Gerçek",
                                     mode="lines", line=dict(color=BLUE, width=2.2)))
            if not anom.empty:
                fig.add_trace(go.Scatter(
                    x=anom["ts"], y=anom["actual"], name="Olağandışı saat", mode="markers",
                    marker=dict(symbol="diamond", size=11, color=ALERT,
                                line=dict(color="white", width=2)),
                    text=anom["note"], customdata=anom["score"],
                    hovertemplate="%{text} (skor %{customdata:.1f})<extra></extra>"))
            fig.update_yaxes(title="Yolculuk sayısı (saatlik)")
            st.plotly_chart(style(fig, 450), width="stretch")
            st.caption("Mavi çizgi gerçekte olan. Turuncu bant modelin \"normalde bu aralıkta olur\" "
                       "dediği yer. Bandın dışına çıkan saatler kırmızı elmasla işaretlenir."
                       if band is not None else
                       "Mavi çizgi gerçekte olan, turuncu çizgi modelin tahmini. Olağandışı saatler ve "
                       "beklenen aralık için \"yıl-dışarıda\" modelini seçin.")

        if pred.empty:
            st.warning("Bu hat ve tarih aralığı için tahmin yok.")
        else:
            mae = (pred["actual"] - pred["predicted"]).abs().mean()
            s1, s2, s3 = st.columns(3)
            s1.markdown(kpi_card("Ortalama hata", f"{mae:,.0f}", "yolculuk/saat, seçilen aralıkta", compact=True),
                        unsafe_allow_html=True)
            s2.markdown(kpi_card("Olağandışı saat", f"{len(anom)}", "bu hat ve aralıkta",
                                 pill="beklenen aralığın dışında" if len(anom) else None,
                                 pill_kind="alert", compact=True), unsafe_allow_html=True)
            s3.markdown(kpi_card("Seçilen aralık", f"{(d1 - d0).days + 1} gün",
                                 f"{d0:%d.%m.%Y} – {d1:%d.%m.%Y}", compact=True), unsafe_allow_html=True)

# --------------------------------------------------------------- anomalies tab
with tab_anomalies:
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
        sel_sev = f2.multiselect("Ciddiyet", list(SEVERITY_EN), default=["Yüksek", "Orta"])
        sel_year = f3.selectbox("Yıl", ["Tümü", 2020, 2021, 2022, 2023, 2024])

        where, params = ["a.run_id = :r"], {"r": run_id}
        if sel_lines:
            where.append("l.line_code = ANY(:codes)")
            params["codes"] = sel_lines
        if sel_sev:
            where.append("a.severity = ANY(:sev)")
            params["sev"] = [SEVERITY_EN[s] for s in sel_sev]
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
            k1.markdown(kpi_card("Olağandışı saat", f"{len(found):,}", "hat ve saat birleşimi olarak", compact=True),
                        unsafe_allow_html=True)
            k2.markdown(kpi_card("Olağandışı gün", f"{per_day.size:,}",
                                 "en az bir saati işaretlenen gün", compact=True), unsafe_allow_html=True)
            k3.markdown(kpi_card("En olağandışı gün", f"{per_day.index[0]:%d.%m.%Y}",
                                 f"{per_day.iloc[0]} hat-saat işaretlendi", compact=True), unsafe_allow_html=True)
            st.write("")

            daily = query("""SELECT ride_date, sum(passages) AS total FROM ridership
                             WHERE ride_date < :end GROUP BY ride_date ORDER BY ride_date""",
                          {"end": DATA_END})
            daily["ride_date"] = pd.to_datetime(daily["ride_date"])
            counts = found.assign(ride_date=pd.to_datetime(found["ride_date"])) \
                          .groupby("ride_date").size().rename("n").reset_index()

            with st.container(border=True, key="card_an_chart"):
                fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                                    row_heights=[0.62, 0.38])
                fig.add_trace(go.Scatter(x=daily["ride_date"], y=daily["total"],
                                         name="Günlük toplam yolculuk", mode="lines",
                                         line=dict(color=BLUE, width=2)), row=1, col=1)
                fig.add_trace(go.Bar(x=counts["ride_date"], y=counts["n"],
                                     name="Olağandışı saat sayısı", marker_color=ALERT), row=2, col=1)
                fig.update_yaxes(title="Yolculuk", row=1, col=1)
                fig.update_yaxes(title="Olağandışı saat", row=2, col=1)
                st.plotly_chart(style(fig, 520), width="stretch")
                st.caption("Üstte tüm raylı hatların günlük toplamı: Mart 2020 ve Nisan–Mayıs 2021'deki "
                           "çukurlar pandemi kapanmalarıdır. Altta o gün kaç hat-saatin olağandışı "
                           "sayıldığı: yılbaşı, bayramlar ve 16 Mart 2020 öne çıkar.")

            with st.container(border=True, key="card_an_table"):
                st.markdown("**En büyük sapmalar** · gerçek ile tahmin arasındaki yolculuk farkına göre, ilk 200")
                found = found.assign(diff=found["actual"] - found["predicted"])
                top = found.reindex(found["diff"].abs().sort_values(ascending=False).index).head(200)
                top = top.assign(severity=top["severity"].map(SEVERITY_TAG))
                st.dataframe(
                    top[["ride_date", "ride_hour", "line_code", "actual", "predicted", "diff",
                         "score", "severity", "note"]].rename(columns={
                        "ride_date": "Tarih", "ride_hour": "Saat", "line_code": "Hat",
                        "actual": "Gerçek", "predicted": "Tahmin", "diff": "Fark", "score": "Skor",
                        "severity": "Ciddiyet", "note": "Not"}),
                    hide_index=True, width="stretch", height=320)

# ---------------------------------------------------------------- models tab
with tab_models:
    with st.container(border=True, key="card_models"):
        st.markdown("**Modellerin başarısı** · hata ne kadar küçükse model o kadar iyi")
        show = runs.copy()
        show["Model"] = show["model_name"].map(MODEL_LABELS).fillna(show["model_name"])
        table = show[["Model", "mae", "rmse", "mape", "train_seconds"]].rename(
            columns={"mae": "MAE", "rmse": "RMSE", "mape": "MAPE (%)", "train_seconds": "Eğitim (sn)"})
        st.dataframe(table.round(2), hide_index=True, width="stretch")

        same_test = show[show["model_name"].isin(
            ["baseline_lag_168h", "random_forest", "random_forest_no_pandemic"])]
        if len(same_test) >= 2:
            fig = go.Figure(go.Bar(
                x=same_test["Model"], y=same_test["mae"].round(1), marker_color=BLUE,
                text=same_test["mae"].round(1), textposition="outside"))
            fig.update_layout(title="Ortalama hata (yolculuk/saat): düşük daha iyi", showlegend=False)
            fig.update_yaxes(title=None)
            st.plotly_chart(style(fig, 330), width="stretch")
        st.caption("İlk üç model aynı dönemi (Ocak–Temmuz 2024) tahmin eder, bu yüzden birbiriyle "
                   "kıyaslanabilir. MAE: ortalama kaç yolculuk yanıldığı. RMSE: büyük hataları daha çok "
                   "cezalandıran ölçü. MAPE: yüzde hata (yalnızca 100 ve üstü yolculuklu saatlerde). "
                   "Yıl-dışarıda modeli 2020–2024'ün tamamını tahmin ettiği için ötekilerle "
                   "karşılaştırılmaz; anomali tespitinde kullanılır.")

st.write("")
st.caption("Not: İBB verisi Ağustos 2024'ten sonra eksiktir; bu yüzden analiz Temmuz 2024'te biter.")
