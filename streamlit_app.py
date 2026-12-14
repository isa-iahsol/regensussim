"""Streamlit front end for the regenerative racing suspension simulator.

The simulation itself lives in regen_suspension.py and is imported unchanged.
Run locally with:  streamlit run streamlit_app.py
"""
import dataclasses
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

import regen_suspension as rs

st.set_page_config(page_title="Regenerative suspension lab", layout="wide")

ROADS = {"Track": "track", "Kerb": "kerb", "Washboard": "wash", "Pothole": "pot"}
FAULTS = ["none", "damper", "spring", "tire", "gen", "gas"]
DEF = dict(road="track", kmh=160, rough=3.3, ks=90, damp=4.4, V=0.32, regen=True, seconds=10,
           p0=5.0, T0=300, pin=20, Tin=300, mi=0.02, leak=0.003, Fx=0, Qd=0.0, mp=0.8, Ff=30,
           charge=True, vent=True, fault="none", fault_at=5.0)
for _k, _v in DEF.items():
    st.session_state.setdefault(_k, _v)


def use_benchmark():
    st.session_state.update(road="track", kmh=160, rough=6.0, ks=55, damp=5.0, V=0.32,
                            regen=True, seconds=10, fault="none")


def current():
    s = st.session_state
    return dict(road=s.road, kmh=float(s.kmh), roughness=float(s.rough), ks=float(s.ks) * 1e3,
                damping=float(s.damp), regen=bool(s.regen), V=float(s.V), p0=float(s.p0),
                T0=float(s.T0), pin=float(s.pin), Tin=float(s.Tin), mi=float(s.mi),
                leak=float(s.leak), Fx=float(s.Fx), Qd=float(s.Qd), mp=float(s.mp),
                Ff=float(s.Ff), charge=bool(s.charge), vent=bool(s.vent), fault=s.fault)


@st.cache_data(show_spinner=False)
def run_cached(params, seconds, fault_at):
    """Run the model and return only plain data (cacheable)."""
    S = replace(rs.Settings(), **params)
    res, sim, hist = rs.run(S, seconds, inject_at=fault_at)
    g, c = sim.g, sim.gc
    rows = [("Heat added", g.Qc), ("Gas energy in", g.Ein), ("Work done on gas", -g.Wb),
            ("Gas energy out", -g.Eout), ("Stored change (dU)", g.m * rs.CV * g.T - g.U0),
            ("Closed twin dU", c.m * rs.CV * c.T - c.U0)]
    return res, hist, rows, sim.cnt["hits"], sim.cnt["lifts"], g.residual()


def fig_history(h):
    fig, ax = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
    t = h["t"]
    ax[0, 0].plot(t, h["Fz"], color="#D9482A")
    ax[0, 0].axhline(rs.FST, ls="--", color="gray")
    ax[0, 0].set_ylabel("Tire load (N)")
    ax[1, 0].plot(t, h["Pe"], color="#0A62E0")
    ax[1, 0].set_ylabel("Electrical power (W)")
    ax[2, 0].plot(t, h["y"], color="#17895D")
    ax[2, 0].set_ylabel("Accumulator piston (mm)")
    for a, (k, kc, lab) in zip(ax[:, 1], (("pg", "pgc", "Gas pressure (bar)"),
                                          ("T", "Tc", "Gas temperature (K)"),
                                          ("m", "mc", "Gas mass (g)"))):
        a.plot(t, h[k], label="open system")
        a.plot(t, h[kc], "--", label="closed twin")
        a.set_ylabel(lab)
    ax[0, 1].legend()
    for a in ax[2]:
        a.set_xlabel("Time (s)")
    fig.tight_layout()
    return fig


def fig_energy(rows):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh([r[0] for r in rows][::-1], [r[1] for r in rows][::-1], color="#0A62E0")
    ax.set_xlabel("Energy (J)")
    ax.set_title("Energy balance")
    fig.tight_layout()
    return fig


def show_result(res, hits, lifts, resid):
    c = st.columns(5)
    c[0].metric("Energy recovered", f"{res.kJ:.2f} kJ")
    c[1].metric("Grip index", f"{res.grip:.1f} %")
    c[2].metric("Ride comfort", f"{res.comfort:.1f} %")
    c[3].metric("Recovered share", f"{res.share:.1f} %")
    c[4].metric("Body acceleration", f"{res.acc_g:.2f} g rms")
    c = st.columns(3)
    c[0].metric("Bump-stop hits", f"{hits}")
    c[1].metric("Tire lift-offs", f"{lifts}")
    c[2].metric("Gas first-law residual", f"{resid:.3f} J")


# ------------------------------------------------------------------ sidebar
sb = st.sidebar
sb.title("Controls")
sb.button("Use benchmark settings", on_click=use_benchmark)
sb.selectbox("Road", list(ROADS.values()), key="road", format_func=lambda v: {x: n for n, x in ROADS.items()}[v])
sb.slider("Speed (km/h)", 60, 300, step=5, key="kmh")
sb.slider("Roughness, Track road (0 to 10)", 0.0, 10.0, step=0.1, key="rough")
sb.slider("Spring rate (kN/m)", 40, 200, step=5, key="ks")
sb.slider("Hydraulic damping (kN\u00b7s/m)", 1.0, 8.0, step=0.1, key="damp")
sb.selectbox("Accumulator volume (L)", [0.16, 0.32, 0.5, 0.75], key="V")
sb.checkbox("Regenerative damper (off = passive)", key="regen")
sb.slider("Run length (s)", 5, 60, step=5, key="seconds")
with sb.expander("Gas accumulator"):
    st.slider("Initial pressure (bar)", 2.0, 20.0, step=0.5, key="p0")
    st.slider("Initial temperature (K)", 250, 400, step=5, key="T0")
    st.slider("Inlet pressure (bar)", 2, 40, step=1, key="pin")
    st.slider("Inlet temperature (K)", 250, 400, step=5, key="Tin")
    st.slider("Inlet mass flow (g/s)", 0.0, 0.2, step=0.005, key="mi")
    st.slider("Outlet flow coefficient (g/s per bar)", 0.0, 0.05, step=0.001, key="leak")
    st.slider("External load on piston (N)", 0, 1000, step=10, key="Fx")
    st.slider("Heat transfer into gas (W)", -50.0, 50.0, step=1.0, key="Qd")
    st.slider("Piston mass (kg)", 0.2, 5.0, step=0.1, key="mp")
    st.slider("Piston friction (N)", 0, 200, step=5, key="Ff")
    st.checkbox("Inlet valve open", key="charge")
    st.checkbox("Outlet valve open", key="vent")
with sb.expander("Failure mode"):
    st.selectbox("Fault", FAULTS, key="fault")
    st.slider("Inject at (s)", 1.0, 50.0, step=1.0, key="fault_at")

# --------------------------------------------------------------------- main
st.title("Regenerative racing suspension lab")
st.caption("One corner of a car with a hydraulic regenerative damper and a nitrogen accumulator. "
           "Python port of the web simulator.")
tab_run, tab_bench, tab_sweep, tab_chal, tab_about = st.tabs(
    ["Run", "Benchmark", "Sweeps", "Challenges", "About"])

with tab_run:
    P = current()
    fault_at = float(st.session_state.fault_at) if P["fault"] != "none" else None
    res, hist, rows, hits, lifts, resid = run_cached(P, float(st.session_state.seconds), fault_at)
    show_result(res, hits, lifts, resid)
    st.pyplot(fig_history(hist))
    st.pyplot(fig_energy(rows))

with tab_bench:
    st.write("Fixed 10 s run on the Track road: 55 kN/m, 5.0 kN\u00b7s/m, 160 km/h, roughness 6/10. "
             "Targets are for comparison only and never change the physics.")
    c = st.columns(4)
    tgt = dict(kJ=c[0].number_input("Energy target (kJ)", value=1.09, step=0.01),
               grip=c[1].number_input("Grip target (%)", value=92.0, step=1.0),
               comfort=c[2].number_input("Comfort target (%)", value=93.0, step=1.0),
               share=c[3].number_input("Recovered share target (%)", value=65.0, step=1.0))
    r, *_ = run_cached(dataclasses.asdict(rs.BENCH), 10.0, None)
    tol = dict(kJ=0.1 * tgt["kJ"], grip=3.0, comfort=3.0, share=5.0)
    table = [dict(Quantity=n, Target=round(tgt[k], 2), Result=round(getattr(r, k), 2),
                  Within_tolerance="Yes" if abs(getattr(r, k) - tgt[k]) <= tol[k] else "No")
             for n, k in (("Energy recovered (kJ)", "kJ"), ("Grip index (%)", "grip"),
                          ("Ride comfort (%)", "comfort"), ("Recovered share (%)", "share"))]
    st.table(table)
    st.caption("Tolerances: 10% for energy, 3 points for grip and comfort, 5 points for the share.")

with tab_sweep:
    name = st.selectbox("Sweep one factor around the benchmark", list(rs.SWEEPS))
    field, vals = rs.SWEEPS[name]
    if st.button("Run sweep"):
        out = []
        for v in vals:
            r, *_ = run_cached(dataclasses.asdict(replace(rs.BENCH, **{field: v})), 10.0, None)
            out.append((v, r))
        st.table([dict(value=str(v), kJ=round(r.kJ, 2), grip=round(r.grip, 1),
                       comfort=round(r.comfort, 1), share=round(r.share, 1)) for v, r in out])
        fig, ax = plt.subplots(figsize=(8, 4.5))
        xs = [str(v) for v, _ in out]
        ax.plot(xs, [r.kJ for _, r in out], "-o", color="#0A62E0")
        ax.set_ylabel("Energy recovered (kJ)", color="#0A62E0")
        ax.set_xlabel(name)
        ax2 = ax.twinx()
        ax2.plot(xs, [r.grip for _, r in out], "-s", color="#D9482A")
        ax2.set_ylabel("Grip index (%)", color="#D9482A")
        st.pyplot(fig)

with tab_chal:
    mode = st.radio("Settings used", ["Settings that pass", "Sidebar settings"], horizontal=True)
    use_side = mode == "Sidebar settings"
    left, right = st.columns(2)
    with left:
        st.subheader("Gas challenges")
        for i, ch in enumerate(rs.GAS_CH):
            if st.button(f"Run: {ch[0]}", key=f"g{i}"):
                status, t = rs.gas_challenge(i, current() if use_side else None)
                st.write(f"{status} at {t:.1f} s (limit {ch[1]} s)")
    with right:
        st.subheader("Road challenges")
        for i, ch in enumerate(rs.ROAD_CH):
            if st.button(f"Run: {ch[0]}", key=f"r{i}"):
                over = ({k: v for k, v in current().items() if k not in ("road", "kmh", "fault")}
                        if use_side else None)
                res_ = rs.road_challenge(i, over)
                st.write(f"{sum(x[4] for x in res_)} of {len(res_)} goals")
                st.table([dict(Goal=k, Value=round(v, 2), Limit=f"{kind} {lim}",
                               Result="pass" if ok else "fail") for k, v, kind, lim, ok in res_])

with tab_about:
    st.markdown(
        "- **Grip index** = 100 \u00d7 (1 \u2212 rms tire-load swing / static load).\n"
        "- **Ride comfort** = 100 / (1 + (body acceleration / 0.6 g)\u00b2), a score defined for this simulator.\n"
        "- **Recovered share** = electrical energy / energy absorbed by the damper.\n"
        "- **Closed twin** = the gas calculation with the same piston motion but no inlet or outlet.\n"
        "- The model covers one corner, vertical motion only, and has not been validated against measurements.")
