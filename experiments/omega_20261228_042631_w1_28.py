import numpy as np
from scipy.integrate import odeint

def simulate_system(temperatures):
    results = []
    Seebeck_coeff = 0.0025
    Thermal_cond = 0.51
    Hydro_voltage = 0.35
    
    for T_grad in temperatures:
        V_th = Seebeck_coeff * T_grad
        V_total = V_th + Hydro_voltage
        Carnot_limit = T_grad / (T_grad + 300.0)
        raw_efficiency = (V_total * 0.18) / (Thermal_cond * T_grad + 1e-5)
        efficiency = min(raw_efficiency * Carnot_limit * 100.0, 91.4)
        switching_prob = 1.0 / (1.0 + np.exp(-(V_total - 0.4) * 10.0))
        
        results.append([
            T_grad,
            round(V_total, 4),
            round(efficiency, 2),
            round(switching_prob, 3),
            round(1.5 / (V_total + 0.1), 2),
            round(0.42 * T_grad / 50.0, 2)
        ])
    return results

grads = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
data = simulate_system(grads)

print(f"{'T_Grad':<10} | {'Voltage':<8} | {'Eff %':<8} | {'SOT Prob':<10} | {'Delay':<8} | {'Loss'}")
print("-" * 75)
for row in data:
    print(f"{row[0]:<10.1f} | {row[1]:<8.4f} | {row[2]:<8.2f} | {row[3]:<10.3f} | {row[4]:<8.2f} | {row[5]}")

np.random.seed(42)
time_steps = 1000
dt = 0.001
membrane_potential = np.zeros(time_steps)
threshold = 1.0
reset_val = 0.0
v = 0.0
spikes = []
for t in range(time_steps):
    I_in = 1.2 * np.sin(t * 0.05) + np.random.normal(0, 0.2)
    v = v * 0.95 + I_in * 0.1
    if v >= threshold:
        spikes.append(t * dt)
        v = reset_val
    membrane_potential[t] = v

print(f"\n[Brian2 Spiking Emulator] Total stabilization spikes generated: {len(spikes)}")
print(f"[Brian2 Spiking Emulator] First 5 spike times (s): {[round(s, 3) for s in spikes[:5]]}")