"""CausalTSF-Repair v5 demonstration: trained systems on real data they were never trained on.

Run with:  streamlit run dashboard/repair_v5_app.py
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

from src.repair_v3.task import CHANNELS, sensor_fault
from src.repair_v4.data import STATIONS
from src.repair_v5.data import AIR, AIR_SENSORS, is_air, periods, series, windows
from src.repair_v5.system import observe

MODELS = ROOT / "dashboard" / "repair_v5_models"
SUMMARY = ROOT / "docs" / "results" / "repair_v5_test_summary.json"
PLACES = {"Transformer station 2, later months": ("station2", "later"), "Beijing Nongzhanguan, last year": ("Nongzhanguan", "final"),
          "Transformer station 1, later months (used in development)": ("station1", "later")}
CASES = {"Target sensor lost (main case)": ("lost", None), "Target sensor noisy (easier case)": ("noisy", 0.3)}
CONDITIONS = {"Normal": None, "Shortcut breaks: sign flips": "sign_flip", "Shortcut breaks: flips with a new rhythm": "inversion",
              "Shortcut breaks: delayed flip": "lagged_inversion", "Shortcut breaks: link lost": "proxy_lost",
              "Third sensor: offset": "offset", "Third sensor: noise": "noise", "Third sensor: stuck": "stuck"}
FAULTY = 2
METHODS = {"v5": "Version 5", "v5_no_check": "Version 5 without the plausibility check", "v5_hard": "Version 5, repair only when 90% sure",
           "no_repair": "No repair", "average_all": "Average of all readers", "median_all": "Median of all readers",
           "fault_training": "Network trained on faults", "network": "Network", "old_reading": "Old reading", "faded_memory": "Faded memory",
           "constant": "Constant average", "perfect_finder": "Perfect finder (reference)"}
GROUPS = {"normal": "Normal", "break": "Broken shortcuts", "fault": "Sensor faults"}
RULES = {"1": "Broken shortcuts: much better than no repair", "2": "Broken shortcuts: better than the old reading",
         "3": "Broken shortcuts: better than training on faults", "4": "Broken shortcuts: better than plain averaging",
         "5": "Normal data: at most 2% worse than no repair", "6": "Sensor faults: not worse than no repair"}
COLOURS = alt.Scale(domain=["Actual", "No repair", "Version 5", "Old reading"], range=["#6b7280", "#d55e00", "#0072b2", "#009e73"])

st.set_page_config(page_title="CausalTSF-Repair version 5", layout="wide")


@st.cache_resource(show_spinner="Loading the trained system")
def load_system(station, case):
    torch.set_num_threads(1)
    saved = torch.load(MODELS / f"{station}_{case}.pt", weights_only=False)            # our own file
    return saved["system"], saved["width"].numpy()


@st.cache_data
def load_series(station):
    data, real = series(station)
    train = slice(*periods(station)["train"])
    if is_air(station):
        raw = pd.read_csv(ROOT / AIR.format(station))
        dates, target = pd.to_datetime(raw[["year", "month", "day", "hour"]]), np.sqrt(raw["O3"].ffill().bfill())
    else:
        path, step = STATIONS[station]
        raw = pd.read_csv(ROOT / path).iloc[::step]
        dates, target = pd.to_datetime(raw["date"]), raw["OT"]
    target = target.to_numpy(np.float32)[train]
    return data.numpy(), real.numpy(), dates.to_numpy(), target.mean(), target.std()


st.title("CausalTSF-Repair version 5: forecasting when a sensor cannot be trusted")
st.caption("Real sensor data. The first sensor carries a copy of the target. The breaks and faults are simulated. "
           "Version 5 also uses one trusted week of readings from an earlier date, which version 4 did not have.")
live, results_tab = st.tabs(["Live repair", "Final test results"])

with live:
    a, b, c, d = st.columns([3, 3, 3, 2])
    station, period = PLACES[a.selectbox("Data", list(PLACES))]
    case, bias = CASES[b.selectbox("Case", list(CASES))]
    shift = CONDITIONS[c.selectbox("Condition", list(CONDITIONS), index=1)]
    age = d.selectbox("Age of the trusted week", [14, 45, 90], format_func=lambda v: f"{v} days")
    if not (MODELS / f"{station}_{case}.pt").exists():
        st.error("The trained system for this choice is missing. Run scripts/save_repair_v5_demo.py first.")
        st.stop()
    system, width = load_system(station, case)
    data, real, dates, mean, std = load_series(station)
    sensors, unit = (AIR_SENSORS, "µg/m³") if is_air(station) else (CHANNELS, "°C")
    target = "Ozone" if is_air(station) else "Oil temperature"
    natural = lambda v: np.clip(np.asarray(v) * std + mean, 0, None) ** 2 if is_air(station) else np.asarray(v) * std + mean
    start, stop = periods(station)[period]
    stop = min(stop, len(data))
    day = st.slider("Forecast start (days into the period)", 0, (stop - start - 192) // 24, (stop - start) // 48)
    first = start + 24 * day
    clean = windows(torch.from_numpy(data), torch.from_numpy(real), first, first + 192, 1, age)
    rng = torch.Generator().manual_seed(day)
    if shift in ("offset", "noise", "stuck"):
        seen, broken = observe(clean, rng, None, bias), sensors[FAULTY]
        seen = seen.replace(now=sensor_fault(seen.now, shift, torch.tensor([FAULTY]), rng))
    else:
        seen, broken = observe(clean, rng, shift, bias), None if shift is None else sensors[0]
    tick = time.perf_counter()
    out = system(seen)
    elapsed = 1000 * (time.perf_counter() - tick)

    p = out["probabilities"][0].numpy()
    top = ["none", *sensors][int(p.argmax())]
    measured = clean.real[0].numpy()
    forecasts = {"No repair": out["before"][0].numpy(), "Version 5": out["soft"][0].numpy(),
                 "Old reading": np.full(96, clean.ref[0, -1].item())}
    actual = natural(clean.future[0])
    error = {k: float(np.abs(natural(v) - actual)[measured].mean()) if measured.any() else float("nan") for k, v in forecasts.items()}
    a, b, c, d, e = st.columns(5)
    a.metric("Chance something is broken", f"{1 - p[0]:.0%}")
    b.metric("Most likely broken", top, help=f"Actually broken: {broken or 'none'}")
    c.metric("Mean error, no repair", f"{error['No repair']:.1f} {unit}")
    d.metric("Mean error, version 5", f"{error['Version 5']:.1f} {unit}", delta=f"{error['Version 5'] - error['No repair']:+.1f} {unit}", delta_color="inverse")
    e.metric("Mean error, old reading", f"{error['Old reading']:.1f} {unit}", help="Repeats the average of the trusted week.")
    if top == (broken or "none"):
        st.success(f"Correct: the system thinks {'nothing is broken' if broken is None else broken + ' is broken'} ({p.max():.0%} sure).")
    else:
        st.warning(f"Wrong: the system thinks {'nothing is broken' if top == 'none' else top + ' is broken'} ({p.max():.0%} sure). "
                   f"The broken sensor is {broken or 'none'}.")

    times, label = dates[first + 96:first + 192], f"{target} ({unit})"
    shown_actual = np.where(measured, actual, np.nan)
    lines = pd.concat([pd.DataFrame({"Time": times, label: v, "Series": n}) for n, v in
                       (("Actual", shown_actual), *((k, natural(v)) for k, v in forecasts.items()))])
    band = pd.DataFrame({"Time": times, "low": natural(forecasts["Version 5"] - width), "high": natural(forecasts["Version 5"] + width)})
    st.altair_chart((alt.Chart(band).mark_area(opacity=0.15, color="#0072b2").encode(x="Time:T", y=alt.Y("low:Q", title=label), y2="high:Q")
        + alt.Chart(lines).mark_line(strokeWidth=2).encode(
            x=alt.X("Time:T", title=None), y=alt.Y(f"{label}:Q", scale=alt.Scale(zero=False)),
            color=alt.Color("Series:N", scale=COLOURS, legend=alt.Legend(orient="top", title=None)),
            strokeDash=alt.condition("datum.Series == 'Actual' || datum.Series == 'Version 5'", alt.value([1, 0]), alt.value([5, 4])),
            tooltip=["Time:T", "Series:N", alt.Tooltip(f"{label}:Q", format=".1f")])).properties(height=360), width="stretch")
    st.caption("The shaded band held 90% of the errors on normal validation data. It is too narrow when a break is missed. "
               f"The actual line is shown only for scoring. This window took {elapsed:.0f} ms.")

    st.subheader("Why the system decided this")
    x, y = st.columns(2)
    chance = pd.DataFrame({"Answer": ["Nothing is wrong", *sensors[:len(p) - 1]], "Probability": p})
    x.altair_chart(alt.Chart(chance).mark_bar(color="#0072b2").encode(
        x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")), y=alt.Y("Answer:N", sort=None, title=None),
        tooltip=["Answer:N", alt.Tooltip("Probability:Q", format=".1%")]).properties(height=240), width="stretch")
    x.caption("Each answer has its own forecast. Version 5 mixes the forecasts by these probabilities.")
    k = FAULTY if broken == sensors[FAULTY] else 0
    history = pd.DataFrame({"Time": dates[first:first + 96], "Reported": seen.now[0, :, k].numpy(), "True": clean.now[0, :, k].numpy()})
    y.altair_chart(alt.Chart(history.melt("Time", var_name="Series")).mark_line().encode(
        x=alt.X("Time:T", title=None), y=alt.Y("value:Q", title=f"{sensors[k]} (standardized)"),
        color=alt.Color("Series:N", scale=alt.Scale(domain=["Reported", "True"], range=["#d55e00", "#6b7280"]),
                        legend=alt.Legend(orient="top", title=None))).properties(height=240), width="stretch")
    y.caption(f"{sensors[0]} also carries the copy of the target, so its reported line differs from the true one even on normal data."
              if k == 0 else "The reported sensor line compared with its true values.")

with results_tab:
    if not SUMMARY.exists():
        st.info("The final test has not finished yet.")
        st.stop()
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    case = CASES[st.radio("Case", list(CASES), horizontal=True, key="results_case")][0]
    sets = {k.rsplit(" ", 1)[0]: v for k, v in summary.items() if k.endswith(case)}
    name = lambda s: "Transformer station 2" if s.startswith("station2") else "Beijing " + s.split()[0]
    st.markdown("**Rules fixed in writing before the test**")
    st.dataframe(pd.DataFrame([{"Rule": text, **{name(s): "Pass" if next(r for q, r in v["rules"].items() if q[0] == n)["passed"] else "Fail"
                                                 for s, v in sets.items()}} for n, text in RULES.items()]), hide_index=True, width="stretch")
    group = st.radio("Error on", list(GROUPS), index=1, format_func=GROUPS.get, horizontal=True)
    st.dataframe(pd.DataFrame([{"Method": text, **{name(s): v["error"][group][m] for s, v in sets.items()}} for m, text in METHODS.items()]).round(3),
                 hide_index=True, width="stretch")
    st.caption("Mean squared error on standardized data, mean of five seeds and three ages of the trusted week. Lower is better.")
