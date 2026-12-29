import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

time_steps = 100
t = np.linspace(0, 10, time_steps)
stress_load = 2.0 * np.sin(2 * np.pi * t / 2.0) + 0.5 * np.random.normal(size=time_steps)
piezo_current = np.maximum(0, stress_load) * 45.0 + 10.0

soh_estimate = np.zeros(time_steps)
soh_estimate[0] = 1.0
degradation_rate = 0.0005
for i in range(1, time_steps):
    healing_effect = 0.0002 if stress_load[i] < 0 else 0.0
    soh_estimate[i] = np.clip(soh_estimate[i-1] - degradation_rate + healing_effect + 0.0001 * piezo_current[i]/50.0, 0.5, 1.0)

neuron_count = 20
membrane_voltages = np.zeros((neuron_count, time_steps))
v = -75.0 * np.ones(neuron_count)
tau = 10.0
R = 1e6

for i in range(1, time_steps):
    dt = 0.1
    I_input = piezo_current[i] * 1e-12 * soh_estimate[i]
    dv = (-v + R * I_input) / tau * dt
    v += dv
    v = np.where(v > -50.0, -75.0, v)
    membrane_voltages[:, i] = v

efficiency_metrics = []
for i in range(0, time_steps, 15):
    eff = float(soh_estimate[i] * 92.5)
    volt_val = float(membrane_voltages[0, i])
    spike_cnt = int(np.sum(membrane_voltages[:, i] == -75.0))
    efficiency_metrics.append({
        "Step": i,
        "Stress_Load_MPa": round(float(stress_load[i]), 3),
        "Piezo_Current_pA": round(float(piezo_current[i]), 3),
        "SoH_Estimate": round(float(soh_estimate[i]), 4),
        "Membrane_Volt_mV": round(volt_val, 2),
        "System_Efficiency_Pct": round(eff, 2)
    })

print("Step | Stress (MPa) | Piezo (pA) | SoH Est | Volt (mV) | Efficiency (%)")
print("-" * 68)
for row in efficiency_metrics:
    print(f"{row['Step']:4d} | {row['Stress_Load_MPa']:12.3f} | {row['Piezo_Current_pA']:10.3f} | {row['SoH_Estimate']:7.4f} | {row['Membrane_Volt_mV']:9.2f} | {row['System_Efficiency_Pct']:14.2f}")