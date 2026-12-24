"""CausalTSF-Repair v4 demonstration: trained models on real data they were never trained or tuned on.

Run with:  streamlit run dashboard/repair_v4_app.py
"""

import functools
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

from src.repair_v3.guard import hide_one
from src.repair_v3.model import StateForecaster
from src.repair_v3.task import CHANNELS, CUE, TARGET, observe, sensor_fault
from src.repair_v4.data import PERIODS, STATIONS, load_windows
from src.repair_v4.system import ACT_LIMIT, repair_forecast

MODELS = ROOT / "dashboard" / "repair_v4_models"
SUMMARY = ROOT / "docs" / "results" / "repair_v4_test_summary.json"
PLACES = {"Station 1, later months": ("station1", "later"), "Station 2, test months": ("station2", "test")}
CASES = {"Oil sensor lost (main case)": ("lost", None), "Oil sensor noisy (easier case)": ("noisy", 0.3)}
CONDITIONS = {"Normal": None, "Shortcut breaks: sign flips": "sign_flip", "Shortcut breaks: flips with a new rhythm": "inversion",
              "Shortcut breaks: delayed flip": "lagged_inversion", "Shortcut breaks: proxy disappears": "proxy_lost",
              "MUFL sensor: offset": "offset", "MUFL sensor: noise": "noise", "MUFL sensor: stuck": "stuck"}
METHODS = {"v4_repair": "Version 4 with repair", "v4_no_repair": "Version 4 without repair", "v4_fault_training": "Version 4 trained on faults",
           "v4_always_repair": "Version 4, always repair", "v4_random_suspect": "Version 4, hide a random sensor",
           "v4_perfect_finder": "Version 4, perfect finder (reference)", "v3_repair": "Version 3 with repair",
           "v3_no_repair": "Version 3 without repair", "v3_fault_training": "Version 3 trained on faults", "training_mean": "Constant average"}
GROUPS = {"normal": "Normal", "shortcut_breaks": "Broken shortcuts", "sensor_faults": "Ordinary faults", "new_faults": "New faults"}
RULES = {"1_cut_25_percent": "Repair cuts error on broken shortcuts by at least 25%",
         "2_beats_fault_training": "Repair beats training on faults on broken shortcuts",
         "3_normal_better_than_v3_and_average": "Normal error at least 25% lower than version 3, and better than the constant average",
         "4_breaks_better_than_average": "Broken shortcuts: better than the constant average",
         "5_warns_80_percent": "Warns on at least 80% of broken shortcuts, at most 10% false alarms",
         "6_little_harm_elsewhere": "Little harm on normal data, ordinary faults and new faults",
         "7_little_harm_in_easier_case": "Easier case: repair adds at most 10% error on broken shortcuts",
         "8_adds_under_2ms": "Adds less than 2 ms per forecast"}
COLOURS = alt.Scale(domain=["Actual", "Before repair", "After repair"], range=["#6b7280", "#d55e00", "#0072b2"])

st.set_page_config(page_title="CausalTSF-Repair version 4", layout="wide")


@st.cache_resource(show_spinner="Loading the trained models")
def load_system(station, period, case, ot_bias):
    torch.set_num_threads(1)
    folder, nets = MODELS / f"{station}_{case}", []
    for name in ("ordinary", "hidden"):
        net = StateForecaster()
        net.load_state_dict(torch.load(folder / f"{name}.pt", weights_only=True))
        nets.append(net.eval())
    finder = torch.load(folder / "finder.pt", weights_only=False)            # our own file
    x, y = load_windows(station, "val", 1)
    x, y = x[len(x) // 4 + 192::16], y[len(y) // 4 + 192::16, :, TARGET]
    x = observe(x, torch.Generator().manual_seed(0), ot_bias=ot_bias)
    with torch.inference_mode():
        widths = [(y - nets[0](x)[..., TARGET]).abs().quantile(0.9, 0)]
        widths += [(y - nets[1](x, hide_one(torch.full((len(x),), k)))[..., TARGET]).abs().quantile(0.9, 0) for k in range(7)]
    return *nets, finder, widths


@st.cache_data
def load_data(station, period):
    path, step = STATIONS[station]
    raw = pd.read_csv(ROOT / path).iloc[::step]
    train = raw["OT"].to_numpy(np.float32)[slice(*PERIODS["train"])]
    x, y = load_windows(station, period, 24)
    return x.numpy(), y.numpy(), pd.to_datetime(raw["date"]).to_numpy()[slice(*PERIODS[period])], train.mean(), train.std()


st.title("CausalTSF-Repair version 4: forecasting when a sensor cannot be trusted")
st.caption("Real transformer data. HUFL carries a copy of oil temperature, and the breaks and faults are simulated.")
live, results_tab = st.tabs(["Live repair", "Final test results"])

with live:
    a, b, c = st.columns(3)
    station, period = PLACES[a.selectbox("Data", list(PLACES))]
    case, ot_bias = CASES[b.selectbox("Case", list(CASES))]
    shift = CONDITIONS[c.selectbox("Condition", list(CONDITIONS), index=2)]
    if not (MODELS / f"{station}_{case}").exists():
        st.error("The trained models for this choice are missing.")
        st.stop()
    ordinary, hidden, finder, widths = load_system(station, period, case, ot_bias)
    xs, ys, dates, mean, std = load_data(station, period)
    index = st.slider("Forecast start (days into the period)", 0, len(xs) - 1, len(xs) // 2)
    clean, future = torch.from_numpy(xs[index:index + 1]), torch.from_numpy(ys[index])
    rng = torch.Generator().manual_seed(index)
    see = functools.partial(observe, ot_bias=ot_bias)
    if shift in ("offset", "noise", "stuck"):
        seen, broken = sensor_fault(see(clean, rng), shift, torch.tensor([CHANNELS.index("MUFL")]), rng), "MUFL"
    else:
        seen, broken = see(clean, rng, shift), None if shift is None else CHANNELS[CUE]
    with torch.inference_mode():
        start = time.perf_counter()
        out = repair_forecast(ordinary, hidden, finder, seen)
        elapsed = 1000 * (time.perf_counter() - start)
    suspect, sure = CHANNELS[int(out["suspect"][0])], float(out["sure"][0])
    alarm, repaired = bool(out["alarm"][0]), bool(out["repaired"][0])

    actual = future[:, TARGET]
    error = lambda p: float((p[0, :, TARGET] - actual).abs().mean() * std)
    a, b, c, d, e = st.columns(5)
    a.metric("Warning", "Something is wrong" if alarm else "None")
    b.metric("Sensor hidden", suspect if repaired else "None", help=f"Actually broken: {broken or 'none'}")
    c.metric("Mean error before repair", f"{error(out['before']):.1f} °C")
    d.metric("Mean error after repair", f"{error(out['after']):.1f} °C",
             delta=f"{error(out['after']) - error(out['before']):+.1f} °C" if repaired else None, delta_color="inverse")
    e.metric("Constant average", f"{error(torch.zeros_like(out['after'])):.1f} °C", help="A forecast that ignores every sensor.")
    if repaired and suspect == broken:
        st.success(f"The system found the broken sensor ({broken}) and forecast again without it.")
    elif repaired:
        st.warning(f"The system hid {suspect}, but the broken sensor is {broken or 'none'}.")
    elif broken and alarm:
        st.warning(f"The system warned that something is wrong. It was only {sure:.0%} sure of its top suspect ({suspect}), so it did not repair. "
                   f"The broken sensor is {broken}.")
    elif broken:
        st.warning(f"{broken} is broken, but the system did not notice. The ordinary forecast is unchanged.")
    elif alarm:
        st.warning("False alarm: nothing is broken. The forecast is unchanged.")

    first = index * 24
    times = dates[first + 96:first + 192]
    celsius = lambda v: np.asarray(v) * std + mean
    after = celsius(out["after"][0, :, TARGET])
    width = widths[int(out["suspect"][0]) + 1 if repaired else 0].numpy() * std
    lines = pd.concat([pd.DataFrame({"Time": times, "OT (°C)": v, "Series": n}) for n, v in
                       (("Actual", celsius(actual)), ("Before repair", celsius(out["before"][0, :, TARGET])), ("After repair", after))])
    band = pd.DataFrame({"Time": times, "low": after - width, "high": after + width})
    st.altair_chart((alt.Chart(band).mark_area(opacity=0.15, color="#0072b2").encode(
        x="Time:T", y=alt.Y("low:Q", title="Oil temperature (°C)"), y2="high:Q")
        + alt.Chart(lines).mark_line(strokeWidth=2).encode(
            x=alt.X("Time:T", title=None), y=alt.Y("OT (°C):Q", scale=alt.Scale(zero=False)),
            color=alt.Color("Series:N", scale=COLOURS, legend=alt.Legend(orient="top", title=None)),
            strokeDash=alt.condition("datum.Series == 'Before repair'", alt.value([5, 4]), alt.value([1, 0])),
            tooltip=["Time:T", "Series:N", alt.Tooltip("OT (°C):Q", format=".1f")])).properties(height=360), width="stretch")
    st.caption("The shaded band is the 90% interval from validation data. It is too narrow when a break is missed. "
               f"The actual line is shown only for scoring. This window took {elapsed:.0f} ms.")

    st.subheader("Why the system decided this")
    x, y = st.columns(2)
    chance = pd.DataFrame({"Answer": ["Nothing is wrong", *CHANNELS], "Probability": out["probabilities"][0].numpy()})
    x.altair_chart(alt.Chart(chance).mark_bar(color="#0072b2").encode(
        x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")), y=alt.Y("Answer:N", sort=None, title=None),
        tooltip=["Answer:N", alt.Tooltip("Probability:Q", format=".1%")]).properties(height=240)
        + alt.Chart(pd.DataFrame({"limit": [ACT_LIMIT]})).mark_rule(color="#d55e00", strokeDash=[5, 4]).encode(x="limit:Q"), width="stretch")
    x.caption("The system repairs only when one sensor passes the dashed 90% line.")
    shown = broken or CHANNELS[CUE]
    k = CHANNELS.index(shown)
    history = pd.DataFrame({"Time": dates[first:first + 96], "Reported": seen[0, :, k].numpy(), "True": clean[0, :, k].numpy()})
    y.altair_chart(alt.Chart(history.melt("Time", var_name="Series")).mark_line().encode(
        x=alt.X("Time:T", title=None), y=alt.Y("value:Q", title=f"{shown} (standardized)"),
        color=alt.Color("Series:N", scale=alt.Scale(domain=["Reported", "True"], range=["#d55e00", "#6b7280"]),
                        legend=alt.Legend(orient="top", title=None))).properties(height=240), width="stretch")
    y.caption("HUFL also carries the copy of oil temperature, so its reported line differs from the true load even on normal data."
              if shown == "HUFL" else "The reported sensor line compared with its true values.")

with results_tab:
    if not SUMMARY.exists():
        st.info("The final test has not finished yet.")
        st.stop()
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    st.markdown("**Rules fixed in writing before the test**")
    st.dataframe(pd.DataFrame([{"Rule": text, **{place: "Pass" if summary[s]["rules"][k] else "Fail" for place, (s, _) in PLACES.items()}}
                               for k, text in RULES.items()]), hide_index=True, width="stretch")
    for place, (s, _) in PLACES.items():
        for title, (kind, _) in CASES.items():
            part = summary[s][kind]
            st.subheader(f"{place}: {title[0].lower() + title[1:]}")
            table = pd.DataFrame([{"Method": METHODS[m], **{GROUPS[g]: v for g, v in row.items()}} for m, row in part["group_ot_mse"].items()])
            st.dataframe(table.round(3), hide_index=True, width="stretch")
    st.caption("Oil temperature mean squared error on standardized data, mean of five seeds. Lower is better.")
