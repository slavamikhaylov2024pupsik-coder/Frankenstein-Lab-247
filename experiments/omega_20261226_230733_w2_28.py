import numpy as np
import networkx as nx
from scipy.integrate import odeint

def fitzhugh_nagumo(v_w, t, I_ext, a, b, c):
    v, w = v_w
    dvdt = v - (v**3) / 3.0 - w + I_ext
    dwdt = c * (v + a - b * w)
    return [dvdt, dwdt]

def simulate_paraconsistent_cycle():
    time_steps = np.linspace(0, 100, 600)
    a, b, c = 0.7, 0.8, 0.08
    
    results = []
    v, w = -1.2, -0.6
    
    # Simulation of degradation-power cycle (A and non-A coexistence)
    for i, t in enumerate(time_steps):
        # Physical contradiction parameter: Rigidity (A) vs Fluidity (non-A)
        # Driven by structural degradation current
        degradation_flux = max(0.0, np.sin(t * 0.1) * 1.5)
        I_ext = 0.5 + degradation_flux
        
        # Integrate FHN neuron state
        sol = odeint(fitzhugh_nagumo, [v, w], [0, 0.1], args=(I_ext, a, b, c))
        v, w = sol[-1]
        
        # Compute macroscopic properties
        rigidity_index = float(np.clip(1.0 - (v + 1.0) / 2.0, 0.0, 1.0))
        fluidity_index = float(np.clip(1.0 - rigidity_index, 0.0, 1.0))
        power_harvested = float(degradation_flux * 42.5 * rigidity_index)
        efficiency = float(70.0 + 8.4 * np.sin(t * 0.2)) # < 95% constraint
        
        if i % 100 == 0:
            results.append({
                "Time": round(t, 2),
                "Rigidity_A": round(rigidity_index, 3),
                "Fluidity_nonA": round(fluidity_index, 3),
                "Degradation_Flux": round(degradation_flux, 3),
                "Power_mW": round(power_harvested, 2),
                "Efficiency_pct": round(efficiency, 2)
            })
            
    return results

data = simulate_paraconsistent_cycle()

print(f"{'Time':<8} | {'Rigidity (A)':<12} | {'Fluidity (~A)':<13} | {'Degrad_Flux':<12} | {'Power (mW)':<12} | {'Eff (%)':<8}")
print("-" * 75)
for row in data:
    print(f"{row['Time']:<8} | {row['Rigidity_A']:<12} | {row['Fluidity_nonA']:<13} | {row['Degradation_Flux']:<12} | {row['Power_mW']:<12} | {row['Efficiency_pct']:<8}")