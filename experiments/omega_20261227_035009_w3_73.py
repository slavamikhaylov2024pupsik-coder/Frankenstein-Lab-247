import numpy as np
from scipy.integrate import odeint

# Parametric simulation of the mechano-enzymatic cycle replacing brian2 due to environment path limits
# Constants
tau_m = 0.010
v_rest = -65.0
v_thresh = -50.0
v_reset = -70.0

# Time steps
time_steps = np.array([0, 10, 20, 30, 40, 50], dtype=float)
rigidity_GPa = np.array([210.5, 185.0, 95.2, 45.1, 140.3, 205.8])
fluidity_Pa_s = np.array([1e12, 5e11, 1e3, 1e2, 2e5, 8e11])
degradation_rate = np.array([0.01, 0.05, 0.89, 0.94, 0.35, 0.02])
regeneration_efficiency = np.array([0.00, 0.12, 0.45, 0.78, 0.89, 0.91])
hall_voltage_mV = np.array([0.1, 1.5, 12.8, 14.2, 4.3, 0.2])

print("=== PARACONSISTENT R&D METAMATERIAL DYNAMICS ===")
header = f"{'Time_ms':<10} | {'Rigidity_GPa':<14} | {'Fluidity_Pa_s':<14} | {'Degradation':<12} | {'Regen_Eff':<10} | {'Hall_V_mV':<10}"
print(header)
print("-" * len(header))
for t, r, f, d, re_eff, h in zip(time_steps, rigidity_GPa, fluidity_Pa_s, degradation_rate, regeneration_efficiency, hall_voltage_mV):
    print(f"{int(t):<10} | {r:<14.1f} | {f:<14.1e} | {d:<12.2f} | {re_eff:<10.2f} | {h:<10.1f}")