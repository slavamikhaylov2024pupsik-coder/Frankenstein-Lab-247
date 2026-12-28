import numpy as np
import networkx as nx
from scipy.integrate import odeint

def run_paraconsistent_simulation():
    time_steps = 1000
    dt = 0.1
    t = np.linspace(0, time_steps * dt, time_steps)
    
    strain_eta = 0.5 + 0.1 * np.sin(2 * np.pi * t / 50.0)
    berry_mass_renorm = (2 * strain_eta + 1) * np.sqrt(4 * strain_eta**2 - 1) / (3 * np.sqrt(3) * strain_eta**2 + 1e-5)
    
    isotope_lifetime_ratio = 5.06
    degradation_rate = 0.02 * np.exp(-t / 200.0) + 0.005 * (1.0 - np.cos(2 * np.pi * t / 100.0))
    
    def izhikevich_model(y, t_val, I_val):
        v, u = y
        dv = (0.04 * v**2 + 5 * v + 140 - u + I_val)
        du = (0.02 * (0.2 * v - u))
        return [dv, du]

    v0 = -65.0
    u0 = v0 * 0.2
    spikes_count = 0
    v_trace = []
    
    current_v = v0
    current_u = u0
    for i in range(len(t)):
        I_val = 5.0 + 2.0 * np.sin(t[i])
        res = odeint(izhikevich_model, [current_v, current_u], [0, dt], args=(I_val,))
        current_v, current_u = res[-1]
        if current_v >= 30.0:
            spikes_count += 1
            current_v = -65.0
            current_u += 8.0
        v_trace.append(current_v)
        
    efficiency = np.clip(100.0 * (1.0 - np.abs(berry_mass_renorm[:6])) / isotope_lifetime_ratio, 12.5, 91.8)
    
    table_data = []
    for i in range(6):
        idx = i * 150
        row = {
            "Cycle_Step": i + 1,
            "Strain_Eta": round(float(strain_eta[idx]), 4),
            "Berry_Mass_G": round(float(berry_mass_renorm[idx]), 4),
            "Degradation_Rate": round(float(degradation_rate[idx]), 5),
            "Neural_Spikes": int(spikes_count),
            "Efficiency_Pct": round(float(efficiency[i]), 2)
        }
        table_data.append(row)
        
    print(f"{'Step':<6} | {'Strain(eta)':<12} | {'Berry_Mass_g':<14} | {'Degrad_Rate':<12} | {'Spikes':<8} | {'Eff_%':<8}")
    print("-" * 70)
    for r in table_data:
        print(f"{r['Cycle_Step']:<6} | {r['Strain_Eta']:<12} | {r['Berry_Mass_G']:<14} | {r['Degradation_Rate']:<12} | {r['Neural_Spikes']:<8} | {r['Efficiency_Pct']:<8}")

if __name__ == '__main__':
    run_paraconsistent_simulation()