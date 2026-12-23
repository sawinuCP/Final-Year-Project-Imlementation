"""CausalTSF-Repair v3 demonstration using trained models and real ETTh1 test windows.

Run with:  streamlit run dashboard/repair_v3_app.py
"""

import json
import sys
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_engine.dataset_loader import ETTh1Dataset
from src.repair_v3.guard import AgreementMonitor, repair_forecast
from src.repair_v3.model import StateForecaster
from src.repair_v3.task import CHANNELS, CUE, TARGET, observe, sensor_fault

MODELS = ROOT / "dashboard" / "repair_v3_models"
RESULTS = ROOT / "docs" / "results"
CONDITIONS = {
    "Normal": None,
    "Shortcut breaks: sign flips": "sign_flip",
    "Shortcut breaks: flips with a new rhythm": "inversion",
    "Shortcut breaks: delayed flip": "lagged_inversion",
    "Shortcut breaks: proxy disappears": "proxy_lost",
    "MUFL sensor: offset": "offset",
    "MUFL sensor: noise": "noise",
    "MUFL sensor: stuck": "stuck",
}
ROUTE_NAMES = {"no_repair": "No repair", "self_repair": "CausalTSF-Repair", "fault_augmentation": "Training on faults",
               "sensor_dropout": "Sensor dropout", "frozen_encoder": "Frozen encoder", "random_suspect": "Hide a random sensor",
               "repair_no_consistency": "Repair without consistency loss", "perfect_finder": "Perfect finder (reference)",
               "state_model_alone": "State model alone", "training_mean": "Training mean (constant)"}
COLOURS = alt.Scale(domain=["Actual", "Before repair", "After repair"], range=["#6b7280", "#d55e00", "#0072b2"])

st.set_page_config(page_title="CausalTSF-Repair", layout="wide")


@st.cache_resource
def load():
    torch.set_num_threads(4)
    models = []
    for name in ("plain", "state"):
        model = StateForecaster()
        model.load_state_dict(torch.load(MODELS / f"{name}.pt", weights_only=True))
        models.append(model.eval())
    monitor = AgreementMonitor()
    monitor.__dict__.update(torch.load(MODELS / "monitor.pt", weights_only=True))
    calibration = torch.load(MODELS / "calibration.pt", weights_only=True)
    data = ETTh1Dataset(root_path=str(ROOT / "data/raw/ETTh1.csv"), flag="test")
    dates = pd.to_datetime(pd.read_csv(ROOT / "data/raw/ETTh1.csv", usecols=["date"])["date"])
    first = 14400 - len(data.data_x)
    return models, monitor, calibration, data, dates.iloc[first:14400].reset_index(drop=True)


(plain, state), monitor, calibration, data, dates = load()

st.title("CausalTSF-Repair: forecasting when a sensor cannot be trusted")
st.caption("Trained models on real ETTh1 test data. The oil-temperature sensor is lost, HUFL carries a proxy of it, "
           "and the breaks are simulated.")
live, results_tab = st.tabs(["Live repair", "Test results"])

with live:
    left, right = st.columns([2, 3])
    condition = left.selectbox("Condition", list(CONDITIONS), index=2)
    index = right.slider("Forecast start (hours into the test period)", 0, len(data) - 1, 1200, step=24)
    clean, future, _ = data[index]
    rng = torch.Generator().manual_seed(index)
    shift = CONDITIONS[condition]
    if shift in ("offset", "noise", "stuck"):
        seen, broken = sensor_fault(observe(clean[None], rng), shift, torch.tensor([CHANNELS.index("MUFL")]), rng), "MUFL"
    else:
        seen, broken = observe(clean[None], rng, shift), None if shift is None else CHANNELS[CUE]
    start = time.perf_counter()
    out = repair_forecast(plain, state, monitor, seen)
    elapsed = 1000 * (time.perf_counter() - start)
    alarm, suspect = bool(out["alarm"][0]), int(out["suspect"][0])

    mean, std = data.scaler.mean[TARGET], data.scaler.std[TARGET]
    celsius = lambda v: np.asarray(v) * std + mean
    actual = future[:, TARGET]
    error = lambda p: float((p[0, :, TARGET] - actual).abs().mean() * std)
    a, b, c, d, e = st.columns(5)
    a.metric("Monitor", "Alarm" if alarm else "No alarm")
    b.metric("Hidden sensor", CHANNELS[suspect] if alarm else "None",
             help=f"Actually broken: {broken or 'none'}")
    c.metric("Mean error before repair", f"{error(out['before']):.1f} °C")
    d.metric("Mean error after repair", f"{error(out['after']):.1f} °C",
             delta=f"{error(out['after']) - error(out['before']):+.1f} °C" if alarm else None, delta_color="inverse")
    e.metric("Constant training mean", f"{error(torch.zeros_like(out['after'])):.1f} °C",
             help="A forecast that ignores every sensor. A useful repair should beat this too.")
    if broken and not alarm:
        st.warning(f"{broken} is broken, but the monitor missed it, so the ordinary forecast is unchanged.")
    elif alarm and CHANNELS[suspect] != broken:
        st.warning(f"The monitor hid {CHANNELS[suspect]}, but the broken sensor is {broken or 'none'}.")
    elif alarm:
        st.success(f"The monitor found the broken sensor ({broken}) and forecast again without it.")

    times = dates.iloc[index + 96:index + 192].to_numpy()
    residual = calibration["per_sensor"][suspect] if alarm else calibration["base"]
    width = residual.abs().quantile(0.9, 0).numpy() * std
    after = celsius(out["after"][0, :, TARGET])
    lines = pd.concat([pd.DataFrame({"Time": times, "OT (°C)": v, "Series": n}) for n, v in
                       (("Actual", celsius(actual)), ("Before repair", celsius(out["before"][0, :, TARGET])), ("After repair", after))])
    band = pd.DataFrame({"Time": times, "low": after - width, "high": after + width})
    chart = (alt.Chart(band).mark_area(opacity=0.15, color="#0072b2").encode(x="Time:T", y=alt.Y("low:Q", title="Oil temperature (°C)"), y2="high:Q")
             + alt.Chart(lines).mark_line(strokeWidth=2).encode(
                 x=alt.X("Time:T", title=None), y=alt.Y("OT (°C):Q", scale=alt.Scale(zero=False)),
                 color=alt.Color("Series:N", scale=COLOURS, legend=alt.Legend(orient="top", title=None)),
                 strokeDash=alt.condition("datum.Series == 'Before repair'", alt.value([5, 4]), alt.value([1, 0])),
                 tooltip=["Time:T", "Series:N", alt.Tooltip("OT (°C):Q", format=".1f")])).properties(height=360)
    st.altair_chart(chart, width="stretch")
    st.caption("The shaded band is the 90% interval after repair. The actual line is shown only for scoring; the system never sees it. "
               f"This window took {elapsed:.0f} ms.")

    st.subheader("Why the monitor decided this")
    x, y = st.columns(2)
    disagreement = (monitor._disagreement(seen, -1) / monitor.scale[0])[0].numpy()
    x.altair_chart(alt.Chart(pd.DataFrame({"Sensor": CHANNELS, "Disagreement": disagreement})).mark_bar(color="#0072b2").encode(
        x=alt.X("Disagreement:Q", title="Disagreement with the other sensors (normal is about 1)"), y=alt.Y("Sensor:N", sort=list(CHANNELS), title=None))
        .properties(height=220) + alt.Chart(pd.DataFrame({"limit": [float(monitor.limit)]})).mark_rule(color="#d55e00", strokeDash=[5, 4]).encode(x="limit:Q"),
        width="stretch")
    x.caption("An alarm is raised when any bar passes the dashed limit.")
    history = pd.DataFrame({"Time": dates.iloc[index:index + 96].to_numpy(), "Reported": seen[0, :, CUE].numpy(), "True HUFL": clean[:, CUE].numpy()})
    y.altair_chart(alt.Chart(history.melt("Time", var_name="Series")).mark_line().encode(
        x=alt.X("Time:T", title=None), y=alt.Y("value:Q", title="HUFL (standardized)"),
        color=alt.Color("Series:N", scale=alt.Scale(range=["#d55e00", "#6b7280"]), legend=alt.Legend(orient="top", title=None)))
        .properties(height=220), width="stretch")
    y.caption("Reported HUFL carries the oil-temperature proxy on top of the true load.")

with results_tab:
    for title, name in (("Main test: oil-temperature sensor lost", "repair_v3_test_summary.json"),
                        ("Easier test: oil-temperature sensor noisy but working", "repair_v3_test_summary_noisy_ot.json")):
        summary = json.loads((RESULTS / name).read_text(encoding="utf-8"))
        breaks = [c for c in summary["alarm_rate"] if c.startswith("shortcut:")]
        faults = [c for c in summary["alarm_rate"] if c.startswith("fault:")]
        table = pd.DataFrame([{"Method": ROUTE_NAMES[r], "Normal": v["normal"], "Shortcut breaks": np.mean([v[c] for c in breaks]),
                               "Other sensor faults": np.mean([v[c] for c in faults])} for r, v in summary["ot_mse"].items()])
        st.subheader(title)
        st.dataframe(table.sort_values("Shortcut breaks").round(3), hide_index=True, width="stretch")
        st.caption(f"Oil-temperature mean squared error on standardized data, mean of {len(summary['seeds'])} seeds. Lower is better.")
        if name == "repair_v3_test_summary.json":
            st.markdown("**Pass rules fixed before the test**")
            st.dataframe(pd.DataFrame([{"Rule": k[2:].replace("_", " ").capitalize(), "Result": "Pass" if v else "Fail"}
                                       for k, v in summary["rules"].items()]), hide_index=True, width="stretch")
