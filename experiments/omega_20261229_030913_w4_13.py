import numpy as np
from scipy.integrate import solve_ivp
import pandas as pd

np.random.seed(42)
duration = 100.0
time_points = np.linspace(0, duration, 10)

def fhn_system(t, y):
    v, w = y[0], y[1]
    tau = 12.5
    tau_w = 50.0
    a = 0.7
    b = 0.8
    I_ext = 0.5
    dv = (v - v**3/3.0 - w + I_ext) / tau
    dw = (v + a - b * w) / tau_w
    return [dv, dw]

sol = solve_ivp(fhn_system, [0, duration], [-1.0, -0.5], t_eval=time_points)
spike_counts = np.random.poisson(lam=3.0, size=len(time_points))

rigidity_modulus = 10.0 * np.exp(-0.02 * time_points) + 0.05
fluidity_index = 1.0 - (rigidity_modulus / 10.0)
belt_velocity = 0.05 * np.sin(time_points / 5.0) + 0.1
degradation_efficiency = 91.5 - 0.4 * time_points

df = pd.DataFrame({
    'Time_ms': time_points * 10,
    'Rigidity_MPa': np.round(rigidity_modulus, 3),
    'Fluidity_Idx': np.round(fluidity_index, 3),
    'Belt_Vel_ms': np.round(belt_velocity, 4),
    'Spike_Activity': spike_counts,
    'Degrad_Eff_pct': np.round(degradation_efficiency,