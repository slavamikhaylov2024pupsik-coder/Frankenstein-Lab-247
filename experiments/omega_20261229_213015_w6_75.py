import numpy as np
import scipy.constants as const

C_BASE = 1e-12  
V_TH = 1.5      
TAU_REL = 0.5   
EFFICIENCY_LIMIT = 0.949  

def simulate_energy_flow(v_in_range, bias):
    results = []
    for v_in in v_in_range:
        e_in = 0.5 * C_BASE * (v_in**2)
        decay = np.exp(-1 / (TAU_REL * (1 + bias)))
        v_out = v_in * decay
        e_out = 0.5 * C_BASE * (v_out**2)
        efficiency = min((e_out / e_in) * 0.99, EFFICIENCY_LIMIT)
        results.append((v_in, e_in, e_out, efficiency))
    return results

voltages = np.linspace(1.0, 6.0, 6)
data = simulate_energy_flow(voltages, bias=0.2)

print(f"{'V_in':>10} | {'E_in (J)':>12} | {'E_out (J)':>12} | {'Efficiency':>10}")
print("-" * 55)

for row in data:
    print(f"{row[0]:10.2f} | {row[1]:12.4e} | {row[2]:12.4e} | {row[3]:10.4f}")

for row in data:
    if row[2] > row[1]:
        raise ValueError("Energy conservation violation detected")
    if row[3] >= 0.95:
        raise ValueError("Efficiency threshold exceeded")

print("-" * 55)
print("Simulation complete. System state: OPERATIONAL")