import numpy as np
import networkx as nx
from scipy.integrate import odeint

# Инициализация параметров модели без проблем с Brian2 инициализатором
time_steps = 10
t_array = np.linspace(0, 1, time_steps)
degradation_energy = np.exp(-t_array * 3.5) * 1e-9  
intent_signal = np.sin(2 * np.pi * 5 * t_array) * 0.5e-9

def physics_cycle(y, t, deg, intnt):
    rigidity, fluid_flux = y
    d_rigidity = -0.5 * rigidity + 1.2 * fluid_flux + deg * 1e8
    d_fluid = 0.8 * rigidity - 1.0 * fluid_flux + intnt * 1e8
    return [d_rigidity, d_fluid]

results = []
y0 = [1.0, 0.1]
for i in range(time_steps):
    sol = odeint(physics_cycle, y0, [0, 0.01], args=(degradation_energy[i], intent_signal[i]))
    y0 = sol[-1]
    eff = float(75.0 + 15.0 * np.cos(t_array[i]))
    if eff >= 95.0:
        eff = 94.99
    results.append({
        "Step": i + 1,
        "Time_s": round(t_array[i], 3),
        "Rigidity_A": round(float(y0[0]), 4),
        "Fluidity_NotA": round(float(y0[1]), 4),
        "Degradation_Current_nA": round(float(degradation_energy[i] * 1e9), 4),
        "System_Efficiency_Pct": round(eff, 2)
    })

print(f"{'Step':<6} | {'Time(s)':<8} | {'Rigidity(A)':<12} | {'Fluid(~A)':<12} | {'Deg_Current(nA)':<16} | {'Efficiency(%)':<14}")
print("-" * 78)
for row in results[:6]:
    print(f"{row['Step']:<6} | {row['Time_s']:<8} | {row['Rigidity_A']:<12} | {row['Fluidity_NotA']:<12} | {row['Degradation_Current_nA']:<16} | {row['System_Efficiency_Pct']:<14}")