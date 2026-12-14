#!/usr/bin/env python3
"""Regenerative racing suspension simulator (Python port).

One corner of a car: body, wheel, tire, spring, hydraulic damper, check-valve
rectifier, nitrogen piston accumulator, hydraulic motor, generator and load.
The accumulator is solved with the open-system first law, next to a closed
"twin" that has the same piston motion but no inlet or outlet.

Commands (python regen_suspension.py -h):
  benchmark   run the target-check benchmark
  sweep NAME  roughness | damping | accumulator | spring | road | regen
  missions    run the gas and road challenges with settings that pass them
  validate    energy balance, hydraulic, frequency and step-size checks
  plot        one run with time-history plots
  live        interactive matplotlib viewer with sliders and buttons
Requires Python 3.9+ and matplotlib (plots and live viewer only).
"""
import argparse
import copy
import math
from dataclasses import dataclass, replace

R_GAS, CV, CP, PAT, G0 = 296.8, 742.0, 1039.0, 1e5, 9.81


@dataclass(frozen=True)
class Model:
    """Fixed model constants."""
    ms: float = 250.0      # sprung mass, kg
    mu: float = 35.0       # wheel mass, kg
    kt: float = 3e5        # tire stiffness, N/m
    ct: float = 300.0      # tire damping, N s/m
    Ap: float = 8e-4       # damper piston area, m^2
    D: float = 1e-6        # motor displacement, m^3/rad
    k: float = 0.3         # generator constant, V s/rad (= N m/A)
    Rint: float = 2.0      # winding resistance, ohm
    fric: float = 40.0     # damper friction, N
    stop: float = 0.05     # bump-stop gap, m
    kb: float = 4e5        # bump-stop stiffness, N/m
    bore: float = 0.06     # accumulator bore, m
    Ch: float = 4e-12      # oil-line compliance, m^3/Pa (numerical stabiliser)


M = Model()
FST = (M.ms + M.mu) * G0
AG = math.pi * (M.bore / 2) ** 2


@dataclass
class Settings:
    road: str = "track"        # track | kerb | wash | pot
    kmh: float = 160.0
    roughness: float = 3.3     # 0 to 10, applies to the track road
    ks: float = 90e3           # spring rate, N/m
    damping: float = 4.4       # motor damping, kN s/m
    regen: bool = True         # False = passive damper, nothing recovered
    V: float = 0.32            # accumulator volume, L
    p0: float = 5.0            # initial gas pressure, bar
    T0: float = 300.0          # initial gas temperature, K
    pin: float = 20.0          # inlet pressure, bar
    Tin: float = 300.0         # inlet temperature, K
    mi: float = 0.02           # inlet mass flow, g/s
    leak: float = 0.003        # outlet flow, g/s per bar above atmosphere
    Fx: float = 0.0            # external load on the gas piston, N
    Qd: float = 0.0            # heat transfer into the gas, W
    mp: float = 0.8            # accumulator piston mass, kg
    Ff: float = 30.0           # accumulator piston friction, N
    charge: bool = True        # inlet valve open
    vent: bool = True          # outlet valve open
    fault: str = "none"        # none | damper | spring | tire | gen | gas

    @property
    def Rl(self):
        """Load resistance that gives the damping setting."""
        return M.Ap ** 2 * M.k ** 2 / (M.D ** 2 * self.damping * 1e3) - M.Rint


def comfort(a_g):
    return 100.0 / (1.0 + (a_g / 0.6) ** 2)


# ----------------------------------------------------------------- roads
_WL = [0.5, 0.8, 1.3, 2.1, 3.4, 5.5, 9, 14, 22, 35]
_AM = [3.5e-4 * w ** 0.8 for w in _WL]


def _sm(p, a, b):
    t = min(1.0, max(0.0, (p - a) / (b - a)))
    return t * t * (3 - 2 * t)


def road(x, kind, mult):
    if kind == "track":
        return mult * sum(a * math.sin(2 * math.pi * x / w + i * 2.399)
                          for i, (a, w) in enumerate(zip(_AM, _WL)))
    if kind == "kerb":
        p = x % 40
        return 0.04 * (_sm(p, 5, 5.25) - _sm(p, 6.2, 6.45))
    if kind == "wash":
        return 0.008 * math.sin(2 * math.pi * x / 2.5) * _sm(x, 0, 4)
    p = x % 25
    return -0.06 * (_sm(p, 5, 5.08) - _sm(p, 5.6, 5.68))


# ------------------------------------------------------------------- gas
class Gas:
    """Nitrogen in a piston cylinder; y is the oil-side travel of the piston."""

    def __init__(s, S):
        V0 = S.V / 1000
        s.Vd = 0.05 * V0
        s.L = (V0 - s.Vd) / AG
        s.y = s.v = 0.0
        s.po = S.p0 * 1e5
        s.T = S.T0
        s.m = S.p0 * 1e5 * V0 / (R_GAS * S.T0)
        s.Ein = s.Eout = s.Wb = s.Qc = 0.0
        s.pg, s.V = S.p0 * 1e5, V0
        s.mi = s.mo = s.t = 0.0
        s.U0 = s.m * CV * s.T

    def residual(s):
        """First-law residual, J (should stay near zero)."""
        return s.m * CV * s.T - s.U0 - (s.Qc - s.Wb + s.Ein - s.Eout)

    def part(s, S, h, open_, gas_leak=0.0, ky=0.0, kv=0.0):
        pg = s.m * R_GAS * s.T / (s.Vd + AG * (s.L - s.y))
        v, y = kv, ky
        if open_:
            F = (s.po - pg) * AG - S.Fx - S.Ff * math.tanh(s.v / 0.005) - 10 * s.v
            v = s.v + F / S.mp * h
            y = s.y + v * h
            if y <= 0:
                y, v = 0.0, max(0.0, v)
            elif y >= 0.95 * s.L:
                y, v = 0.95 * s.L, min(0.0, v)
        Vdot = -AG * v
        mi = S.mi * 1e-3 if (open_ and S.charge and S.pin * 1e5 > pg) else 0.0
        mo = 0.0
        if open_:
            if S.vent:
                mo += S.leak * 1e-3 * max(0.0, pg - PAT) / 1e5
            mo += 5e-5 * gas_leak * max(0.0, pg - PAT) / 1e5
        dT = (S.Qd - pg * Vdot + mi * (CP * S.Tin - CV * s.T)
              - mo * R_GAS * s.T) / (s.m * CV) * h
        s.Ein += mi * CP * S.Tin * h
        s.Eout += mo * CP * s.T * h
        s.Wb += pg * Vdot * h
        s.Qc += S.Qd * h
        s.T = min(1500.0, max(120.0, s.T + dT))
        s.m = max(1e-7, s.m + (mi - mo) * h)
        s.y, s.v, s.mi, s.mo = y, v, mi, mo
        s.t += h
        s.V = s.Vd + AG * (s.L - y)
        s.pg = s.m * R_GAS * s.T / s.V


# ------------------------------------------------------------ simulation
class Sim:
    def __init__(s, S=None):
        s.S = S or Settings()
        s.reset()

    def reset(s):
        s.zs = s.vs = s.zu = s.vu = 0.0
        s.x = s.E = s.sev = 0.0
        s.inj = False
        s.g = Gas(s.S)
        s.gc = copy.copy(s.g)           # closed twin
        s.cnt = dict(t=0.0, loss=0.0, ac2=0.0, hits=0, lifts=0, ph=False, pl=False)
        s.Fz, s.Pe, s.Pa, s.ac, s.d = FST, 0.0, 0.0, 0.0, 0.0

    def reset_gas(s):
        s.g = Gas(s.S)
        s.gc = copy.copy(s.g)

    def inject(s):
        if s.S.fault != "none":
            s.sev, s.inj = 0.0, True

    def repair(s):
        s.sev, s.inj = 0.0, False

    def step(s, h):
        S, g = s.S, s.g
        fm = S.fault if s.inj else "none"
        if s.inj and s.sev < 1.0:
            s.sev = min(1.0, s.sev + h / 2)
        sev = s.sev
        ksE = S.ks * (1 - 0.55 * sev) if fm == "spring" else S.ks
        ktE = M.kt * (1 - 0.6 * sev) if fm == "tire" else M.kt
        fade = 1 - 0.65 * sev if fm == "damper" else 1.0
        RL = S.Rl + 1e6 * max(0.0, sev - 0.3) if fm == "gen" else S.Rl
        Rt = M.Rint + RL
        mult, v = S.roughness * 0.3, S.kmh / 3.6
        zr = road(s.x, S.road, mult)
        vr = (road(s.x + v * h, S.road, mult) - zr) / h
        s.x += v * h
        d, vrel = s.zs - s.zu, s.vs - s.vu
        sg = 1.0 if vrel >= 0 else -1.0
        Q = M.Ap * abs(vrel)
        if S.regen:
            Fd = M.Ap * max(0.0, g.po - PAT) * math.tanh(abs(vrel) / 0.005) * fade
        else:
            c0 = M.Ap ** 2 * M.k ** 2 / (M.D ** 2 * (M.Rint + S.Rl))
            Fd = c0 * abs(vrel) * fade
        Fd += M.fric * math.tanh(abs(vrel) / 0.01)
        Fb = (-M.kb * (d - M.stop) if d > M.stop
              else -M.kb * (d + M.stop) if d < -M.stop else 0.0)
        Fs = -ksE * d + (ksE - S.ks) * (M.ms * G0 / S.ks) + Fb - sg * Fd
        Ft = max(-FST, ktE * (zr - s.zu) + (ktE - M.kt) * (FST / M.kt)
                 + M.ct * (vr - s.vu))
        au = (-Fs + Ft) / M.mu
        s.vs += Fs / M.ms * h
        s.vu += au * h
        s.zs += s.vs * h
        s.zu += s.vu * h
        # gas, closed twin and hydraulic line
        Rh = M.k ** 2 / (M.D ** 2 * Rt)
        g.part(S, h, True, sev if fm == "gas" else 0.0)
        s.gc.part(S, h, False, 0.0, g.y, g.v)
        Qr = Q if S.regen else 0.0
        g.po = max(PAT, (g.po + h / M.Ch * (Qr - AG * g.v + PAT / Rh))
                   / (1 + h / (M.Ch * Rh)))
        I = M.k * ((g.po - PAT) / Rh / M.D) / Rt
        Pe = I * I * RL if S.regen else 0.0
        s.E += Pe * h
        s.Fz, s.Pe, s.Pa, s.ac, s.d = FST + Ft, Pe, Fd * abs(vrel), Fs / M.ms, d
        c = s.cnt
        c["t"] += h
        low = s.Fz < 1
        if low:
            c["loss"] += h
        c["ac2"] += s.ac * s.ac * h
        hit = abs(d) > M.stop
        if hit and not c["ph"]:
            c["hits"] += 1
        c["ph"] = hit
        if low and not c["pl"]:
            c["lifts"] += 1
        c["pl"] = low


@dataclass
class Result:
    kJ: float
    grip: float
    comfort: float
    share: float
    acc_g: float
    rms: float
    loss_pct: float
    hits: int


def run(S, T=10.0, h=2.5e-4, record=0.005, inject_at=None):
    """Run T seconds. Returns (Result, Sim, history dict)."""
    sim = Sim(S)
    e = pa = f2 = a2 = 0.0
    hist = {k: [] for k in ("t", "Fz", "Pe", "pg", "T", "V", "m",
                            "pgc", "Tc", "Vc", "mc", "y")}
    nxt = 0.0
    n = round(T / h)
    for i in range(n):
        if inject_at is not None and i * h >= inject_at and not sim.inj:
            sim.inject()
        sim.step(h)
        e += sim.Pe * h
        pa += sim.Pa * h
        f2 += (sim.Fz - FST) ** 2 * h
        a2 += sim.ac ** 2 * h
        if record and i * h >= nxt:
            nxt += record
            g, c = sim.g, sim.gc
            for k, val in zip(hist, (i * h, sim.Fz, sim.Pe, g.pg / 1e5, g.T, g.V * 1e6,
                                     g.m * 1e3, c.pg / 1e5, c.T, c.V * 1e6, c.m * 1e3,
                                     g.y * 1e3)):
                hist[k].append(val)
    t = n * h
    a = math.sqrt(a2 / t) / G0
    res = Result(e / 1e3, 100 * (1 - math.sqrt(f2 / t) / FST), comfort(a),
                 100 * e / pa if pa > 1e-9 else 0.0, a, math.sqrt(f2 / t),
                 100 * sim.cnt["loss"] / sim.cnt["t"], sim.cnt["hits"])
    return res, sim, hist


BENCH = Settings(road="track", kmh=160, roughness=6, ks=55e3, damping=5.0)


def fmt(r):
    return (f"{r.kJ:6.2f} kJ  grip {r.grip:5.1f}%  comfort {r.comfort:5.1f}%  "
            f"share {r.share:5.1f}%  body {r.acc_g:4.2f} g")


# ----------------------------------------------------------- commands
def cmd_benchmark(a):
    r = run(BENCH, 10.0)[0]
    print("Benchmark: 55 kN/m, 5.0 kN s/m, 160 km/h, roughness 6/10, 10 s, Track road")
    for name, val, tgt, tol in (("Energy recovered (kJ)", r.kJ, 1.09, 0.109),
                                ("Grip (%)", r.grip, 92, 3),
                                ("Ride comfort (%)", r.comfort, 93, 3),
                                ("Recovered share (%)", r.share, 65, 5)):
        print(f"  {name:24s} {val:7.2f}  target {tgt:6.2f}  "
              f"{'match' if abs(val - tgt) <= tol else 'miss'}")


SWEEPS = {
    "roughness": ("roughness", [0, 2, 4, 6, 8, 10]),
    "damping": ("damping", [2, 3, 4.4, 5, 6, 8]),
    "accumulator": ("V", [0.16, 0.32, 0.5, 0.75]),
    "spring": ("ks", [40e3, 55e3, 90e3, 150e3]),
    "road": ("road", ["track", "kerb", "wash", "pot"]),
    "regen": ("regen", [True, False]),
}


def cmd_sweep(a):
    field, vals = SWEEPS[a.name]
    rows = []
    for v in vals:
        r = run(replace(BENCH, **{field: v}), 10.0)[0]
        rows.append((v, r))
        print(f"{a.name:12s} = {str(v):8s} {fmt(r)}")
    if a.save:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = [str(v) for v, _ in rows]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(xs, [r.kJ for _, r in rows], "-o", color="#0A62E0")
        ax.set_ylabel("Energy recovered (kJ)", color="#0A62E0")
        ax.set_xlabel(a.name)
        ax2 = ax.twinx()
        ax2.plot(xs, [r.grip for _, r in rows], "-s", color="#D9482A")
        ax2.set_ylabel("Grip index (%)", color="#D9482A")
        fig.savefig(f"{a.save}_{a.name}.png", dpi=120, bbox_inches="tight")
        print("saved", f"{a.save}_{a.name}.png")


GAS_CH = [  # name, time limit s, hold s, test, settings that pass it
    ("Fill to 12 bar", 40, 0, lambda g: g.pg >= 12e5, dict(mi=0.2, vent=False)),
    ("Hold 8 to 10 bar", 90, 8, lambda g: 8e5 <= g.pg <= 10e5, dict(mi=0.05)),
    ("Piston at 50 to 70 mm", 60, 5, lambda g: 0.05 <= g.y <= 0.07,
     dict(p0=2.0, charge=False, vent=False)),
]
ROAD_CH = [  # name, road, km/h, metres, fault, fault at, goals, passing settings
    ("Kerb hopper", "kerb", 180, 1200, "none", 0, [("loss", "max", 16), ("hits", "max", 0),
     ("Wh", "min", 1.5)], dict(ks=125e3, damping=4.4, roughness=3.3)),
    ("Washboard run", "wash", 140, 800, "none", 0, [("loss", "max", 12), ("acc", "max", 0.75),
     ("Wh", "min", 2.0)], dict(ks=150e3, damping=2.6, roughness=3.3)),
    ("Spring failure", "track", 220, 1500, "spring", 0.5, [("loss", "max", 6), ("hits", "max", 1),
     ("Wh", "min", 0.3)], dict(ks=150e3, damping=4.4, roughness=3.3)),
    ("Dead generator", "kerb", 200, 1200, "gen", 0.4, [("loss", "max", 20), ("acc", "max", 0.6),
     ("Wh", "min", 0.8)], dict(ks=60e3, damping=4.4, roughness=3.3, slow=90)),
]


def gas_challenge(i, over=None, h=2.5e-4):
    name, lim, hold, ok, good = GAS_CH[i]
    sim = Sim(replace(Settings(), **(over if over is not None else good)))
    held = 0.0
    while sim.g.t < lim:
        sim.step(h)
        held = held + h if ok(sim.g) else 0.0
        if ok(sim.g) and held >= hold:
            return "Complete", sim.g.t
    return "Time out", sim.g.t


def road_challenge(i, over=None, h=2.5e-4):
    name, kind, kmh, dist, fault, at, goals, good = ROAD_CH[i]
    o = dict(over if over is not None else good)
    slow = o.pop("slow", None)
    sim = Sim(replace(Settings(), road=kind, kmh=kmh, fault=fault, **o))
    inj = False
    while sim.x < dist:
        if fault != "none" and not inj and sim.x >= at * dist:
            sim.inject()
            inj = True
            if slow:
                sim.S.kmh = slow
        sim.step(h)
    c = sim.cnt
    val = dict(loss=100 * c["loss"] / c["t"], hits=c["hits"], Wh=sim.E / 3600,
               acc=math.sqrt(c["ac2"] / c["t"]) / G0)
    out = [(k, val[k], kind_, lim, val[k] <= lim if kind_ == "max" else val[k] >= lim)
           for k, kind_, lim in goals]
    return out


def cmd_missions(a):
    print("Gas challenges (settings that pass):")
    for i, ch in enumerate(GAS_CH):
        status, t = gas_challenge(i)
        print(f"  {ch[0]:24s} {status:9s} {t:5.1f} s   {ch[4]}")
    print("Road challenges (settings that pass):")
    for i, ch in enumerate(ROAD_CH):
        res = road_challenge(i)
        n = sum(r[4] for r in res)
        print(f"  {ch[0]:16s} {n} of {len(res)} goals")
        for k, v, kind_, lim, ok in res:
            print(f"      {k:5s} {v:7.2f}  ({kind_} {lim})  {'pass' if ok else 'fail'}")


def cmd_validate(a):
    r, sim, _ = run(replace(BENCH), 60.0, record=0)
    print(f"Energy residual, open system, 60 s : {sim.g.residual():.3f} J "
          f"(gas out {sim.g.Eout:.0f} J)")
    print(f"Energy residual, closed twin       : {sim.gc.m * CV * sim.gc.T - sim.gc.U0 - (sim.gc.Qc - sim.gc.Wb):.3f} J")
    _, sim, _ = run(replace(BENCH, charge=False, vent=False), 30.0, record=0)
    print(f"Closed twin vs open, valves shut   : dp {abs(sim.g.pg - sim.gc.pg):.3g} Pa, "
          f"dT {abs(sim.g.T - sim.gc.T):.3g} K")
    S = replace(Settings(), damping=4.4)
    sim = Sim(S)
    Rt, Q = M.Rint + S.Rl, 4e-5
    Rh = M.k ** 2 / (M.D ** 2 * Rt)
    for _ in range(20000):
        sim.g.po = max(PAT, (sim.g.po + 2.5e-4 / M.Ch * (Q + PAT / Rh)) / (1 + 2.5e-4 / (M.Ch * Rh)))
    print(f"Steady oil pressure drop           : {sim.g.po - PAT:.0f} Pa, analytic {Rh * Q:.0f} Pa")
    S = replace(Settings(), regen=False, damping=1.0, roughness=0, ks=90e3)
    sim, cross, prev = Sim(S), [], 0.01
    sim.zs = 0.01
    for i in range(40000):
        sim.step(2.5e-4)
        if prev > 0 >= sim.zs:
            cross.append(i * 2.5e-4)
        prev = sim.zs
    f = (len(cross) - 1) / (cross[-1] - cross[0])
    ke = 90e3 * M.kt / (90e3 + M.kt)
    print(f"Body bounce frequency              : {f:.2f} Hz, analytic {math.sqrt(ke / M.ms) / (2 * math.pi):.2f} Hz")
    print("Step-size convergence (benchmark, 10 s):")
    for h in (5e-4, 2.5e-4, 1.25e-4):
        print(f"  h = {h * 1e3:5.3f} ms  {fmt(run(BENCH, 10.0, h, record=0)[0])}")


def cmd_plot(a):
    import matplotlib
    if a.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = replace(Settings(), road=a.road, kmh=a.kmh, roughness=a.roughness, ks=a.ks * 1e3,
                damping=a.damping, fault=a.fault)
    res, sim, h = run(S, a.seconds, inject_at=a.fault_at if a.fault != "none" else None)
    print(fmt(res))
    fig, ax = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
    t = h["t"]
    ax[0, 0].plot(t, h["Fz"], color="#D9482A"); ax[0, 0].axhline(FST, ls="--", color="gray")
    ax[0, 0].set_ylabel("Tire load (N)")
    ax[1, 0].plot(t, h["Pe"], color="#0A62E0"); ax[1, 0].set_ylabel("Electrical power (W)")
    ax[2, 0].plot(t, h["y"], color="#17895D"); ax[2, 0].set_ylabel("Accumulator piston (mm)")
    for a_, (k, kc, lab) in zip(ax[:, 1], (("pg", "pgc", "Gas pressure (bar)"),
                                           ("T", "Tc", "Gas temperature (K)"),
                                           ("m", "mc", "Gas mass (g)"))):
        a_.plot(t, h[k], label="open"); a_.plot(t, h[kc], "--", label="closed twin")
        a_.set_ylabel(lab)
    ax[0, 1].legend()
    for a_ in ax[2]:
        a_.set_xlabel("Time (s)")
    fig.tight_layout()
    g, c = sim.g, sim.gc
    fig2, a2 = plt.subplots(figsize=(8, 4))
    rows = [("Heat added", g.Qc), ("Gas energy in", g.Ein), ("Work done on gas", -g.Wb),
            ("Gas energy out", -g.Eout), ("Stored change (dU)", g.m * CV * g.T - g.U0),
            ("Closed twin dU", c.m * CV * c.T - c.U0)]
    a2.barh([r[0] for r in rows][::-1], [r[1] for r in rows][::-1], color="#0A62E0")
    a2.set_xlabel("Energy (J)"); a2.set_title("Energy balance")
    fig2.tight_layout()
    if a.save:
        fig.savefig(f"{a.save}_history.png", dpi=120); fig2.savefig(f"{a.save}_energy.png", dpi=120)
        print("saved", a.save + "_history.png,", a.save + "_energy.png")
    else:
        plt.show()


def cmd_live(a, frames=None):
    """Interactive viewer. Vertical motion in the scene is drawn x6."""
    import matplotlib
    if frames:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Circle, Polygon, Rectangle
    from matplotlib.widgets import Button, RadioButtons, Slider
    from collections import deque
    S = replace(BENCH, damping=4.4, roughness=3.3, ks=90e3)
    sim = Sim(S)
    N, K, ts = 600, 6.0, [0.25]
    run_ = [True]
    buf = {k: deque([v0] * N, maxlen=N) for k, v0 in (("Fz", FST), ("Pe", 0.0), ("pg", S.p0), ("ac", 0.0))}
    fig = plt.figure(figsize=(14, 8))
    sc = fig.add_axes([0.05, 0.60, 0.62, 0.36])
    sc.set_xlim(-4, 3.2); sc.set_ylim(-0.7, 1.7); sc.set_aspect("equal"); sc.axis("off")
    axs = [fig.add_axes([0.05, 0.38 - 0.16 * i, 0.62, 0.12]) for i in range(3)]
    lines = [a_.plot(range(N), [0] * N, color=c)[0]
             for a_, c in zip(axs, ("#D9482A", "#0A62E0", "#17895D"))]
    for a_, lab in zip(axs, ("Tire load (N)", "Electrical power (W)", "Gas pressure (bar)")):
        a_.set_ylabel(lab, fontsize=8); a_.tick_params(labelsize=7)
    road_l, = sc.plot([], [], color="#2B3440", lw=3)
    wheel = Circle((0, 0), 0.34, fc="#1A1F26"); sc.add_patch(wheel)
    body = Polygon([[0, 0]] * 12, fc="#D7263D"); sc.add_patch(body)
    spring, = sc.plot([], [], color="#F0B323", lw=2)
    acc_out = Rectangle((2.5, 0.2), 0.35, 1.2, fc="white", ec="k"); sc.add_patch(acc_out)
    gas_r = Rectangle((2.5, 0.2), 0.35, 0.6, fc="#5A7DE0"); sc.add_patch(gas_r)
    txt = fig.text(0.70, 0.97, "", family="monospace", fontsize=8, va="top")
    ttl = sc.text(-3.9, 1.55, "", fontsize=10, color="#D9482A")
    body_pts = [(-3.5, .1), (-3.55, .45), (-3.3, .52), (-2.5, .95), (-1.4, .98), (-.9, .55),
                (-.1, .4), (.1, .2), (.1, .0), (-.1, -.05), (-3.3, -.05), (-3.5, .1)]

    def widget(rect, cls, *a_, **k):
        return cls(fig.add_axes(rect), *a_, **k)
    sl = {n: widget([0.80, 0.70 - 0.045 * i, 0.16, 0.025], Slider, n, lo, hi, valinit=v, valfmt="%.3g")
          for i, (n, lo, hi, v) in enumerate((("Speed km/h", 60, 300, 160), ("Roughness /10", 0, 10, 3.3),
                                             ("Spring kN/m", 40, 200, 90), ("Damping kN s/m", 1, 8, 4.4),
                                             ("Inlet g/s", 0, 0.2, 0.02), ("Heat W", -50, 50, 0)))}

    def on_sl(_):
        S.kmh, S.roughness, S.ks = sl["Speed km/h"].val, sl["Roughness /10"].val, sl["Spring kN/m"].val * 1e3
        S.damping, S.mi, S.Qd = sl["Damping kN s/m"].val, sl["Inlet g/s"].val, sl["Heat W"].val
    for s_ in sl.values():
        s_.on_changed(on_sl)
    rr = widget([0.72, 0.30, 0.1, 0.14], RadioButtons, ("track", "kerb", "wash", "pot"))
    rf = widget([0.84, 0.30, 0.1, 0.14], RadioButtons, ("none", "damper", "spring", "tire", "gen", "gas"))
    rr.on_clicked(lambda v: setattr(S, "road", v)); rf.on_clicked(lambda v: setattr(S, "fault", v))
    btns = []

    def button(x, y, label, fn):
        b = widget([x, y, 0.1, 0.04], Button, label); b.on_clicked(fn); btns.append(b)
    button(0.72, 0.22, "Inlet valve", lambda e: setattr(S, "charge", not S.charge))
    button(0.84, 0.22, "Outlet valve", lambda e: setattr(S, "vent", not S.vent))
    button(0.72, 0.15, "Regen / passive", lambda e: setattr(S, "regen", not S.regen))
    button(0.84, 0.15, "Inject fault", lambda e: sim.inject())
    button(0.72, 0.08, "Repair", lambda e: sim.repair())
    button(0.84, 0.08, "Reset gas", lambda e: sim.reset_gas())

    def update(_):
        if run_[0]:
            for _i in range(int(0.033 * ts[0] / 2.5e-4)):
                sim.step(2.5e-4)
            buf["Fz"].append(sim.Fz); buf["Pe"].append(sim.Pe); buf["pg"].append(sim.g.pg / 1e5)
            buf["ac"].append(sim.ac)
        xs = [sim.x + (i / 50 - 4) for i in range(0, 361)]
        mult = S.roughness * 0.3
        road_l.set_data([i / 50 - 4 for i in range(361)], [K * road(xx, S.road, mult) - 0.34 for xx in xs])
        hub = K * sim.zu
        wheel.center = (0, hub)
        lift = K * sim.zs
        body.set_xy([(px, py + lift + 0.62) for px, py in body_pts])
        spring.set_data([-0.1] * 2, [hub + 0.3, lift + 0.7])
        g = sim.g
        gas_r.set_height(1.2 * (g.L - g.y) / g.L)
        gas_r.set_facecolor((min(1, max(0, (g.T - 260) / 160)), 0.35, 0.8))
        ttl.set_text(f"FAULT {S.fault} {sim.sev * 100:.0f}%" if sim.inj else "")
        for ln, a_, k in zip(lines, axs, ("Fz", "Pe", "pg")):
            d = list(buf[k]); ln.set_ydata(d)
            a_.set_ylim(min(d) - 1e-9, max(d) * 1.1 + 1e-6)
        c = sim.cnt
        a_rms = math.sqrt(sum(v * v for v in buf["ac"]) / N) / G0
        f_rms = math.sqrt(sum((v - FST) ** 2 for v in buf["Fz"]) / N)
        txt.set_text(f"grip index   {100 * (1 - f_rms / FST):5.1f} %\ncomfort      {comfort(a_rms):5.1f} %\n"
                     f"power now    {sim.Pe:6.0f} W\nenergy bank  {sim.E / 3600:6.3f} Wh\n"
                     f"gas {g.pg / 1e5:5.2f} bar {g.T:4.0f} K {g.m * 1e3:5.2f} g\n"
                     f"closed twin  {sim.gc.pg / 1e5:5.2f} bar\nbump hits {c['hits']}  lift-offs {c['lifts']}\n"
                     f"inlet {'open' if S.charge else 'shut'}  outlet {'open' if S.vent else 'shut'}  "
                     f"{'regen' if S.regen else 'passive'}")
    ani = FuncAnimation(fig, update, interval=33, cache_frame_data=False)
    if frames:
        for i in range(frames):
            update(i)
        fig.savefig("live_check.png", dpi=80)
        print("live viewer built and stepped", frames, "frames; saved live_check.png")
    else:
        plt.show()
    return ani


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("benchmark").set_defaults(fn=cmd_benchmark)
    s = sub.add_parser("sweep"); s.add_argument("name", choices=SWEEPS); s.add_argument("--save")
    s.set_defaults(fn=cmd_sweep)
    sub.add_parser("missions").set_defaults(fn=cmd_missions)
    sub.add_parser("validate").set_defaults(fn=cmd_validate)
    s = sub.add_parser("plot")
    s.add_argument("--road", default="track", choices=("track", "kerb", "wash", "pot"))
    s.add_argument("--kmh", type=float, default=160); s.add_argument("--roughness", type=float, default=6)
    s.add_argument("--ks", type=float, default=55, help="kN/m"); s.add_argument("--damping", type=float, default=5.0)
    s.add_argument("--seconds", type=float, default=10)
    s.add_argument("--fault", default="none", choices=("none", "damper", "spring", "tire", "gen", "gas"))
    s.add_argument("--fault-at", type=float, default=5.0); s.add_argument("--save", help="file prefix")
    s.set_defaults(fn=cmd_plot)
    s = sub.add_parser("live"); s.add_argument("--check-frames", type=int, default=0)
    s.set_defaults(fn=lambda a: cmd_live(a, a.check_frames))
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
