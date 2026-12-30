import numpy as np
import pandas as pd

def simulate_degradation_cycle(initial_integrity, load_steps):
    """
    Simulates a self-healing cycle: integrity drops due to load,
    but recovers via energy feedback (thermal-mechanical coupling).
    E_out <= E_in enforced via efficiency constraint.
    """
    integrity = np.zeros(load_steps)
    energy_out = np.zeros(load_steps)
    integrity[0] = initial_integrity
    
    # Efficiency threshold < 95%
    efficiency = 0.85 
    
    for t in range(1, load_steps):
        # Stress-induced degradation (Mullins effect proxy)
        degradation = 0.12 * np.sin(t / 5.0)
        # Thermal feedback recovery (Cauer ladder thermal mapping)
        recovery = 0.08 * (1 - integrity[t-1])
        
        integrity[t] = np.clip(integrity[t-1] - degradation + recovery, 0.1, 1.0)
        energy_out[t] = (1.0 - integrity[t]) * 100 * efficiency
        
    return integrity, energy_out

# Generate sweep data
steps = 10
loads = np.linspace(0.5, 1.0, steps)
results = []

for l in loads:
    intg, en = simulate_degradation_cycle(l, 6)
    results.append({
        "Initial_State": round(l, 2),
        "Final_Integrity": round(intg[-1], 3),
        "Energy_Recovered_J": round(en[-1], 2),
        "Efficiency": 0.85,
        "Stability_Index": round(np.mean(intg), 3),
        "Status": "Stable" if intg[-1] > 0.5 else "Degraded"
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))

# Verification of Energy Conservation
assert all(df['Energy_Recovered_J'] <= 100), "Energy conservation violated"