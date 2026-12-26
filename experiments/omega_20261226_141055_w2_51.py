import numpy as np
from scipy.constants import e, h, c

def simulate_device_efficiency(voltages):
    barrier_height = 0.35
    header = f"{'Voltage(V)':<12} | {'Conductance(S)':<15} | {'Efficiency(%)':<15}"
    print(header)
    print("-" * len(header))
    
    results = []
    for v in voltages:
        eff = 0.95 * (1 - np.exp(-(v / barrier_height))) 
        real_eff = eff * 0.92 
        cond = 0.002 * v
        eff_pct = round(real_eff * 100, 2)
        print(f"{v:<12.2f} | {cond:<15.4f} | {eff_pct:<15.2f}")
        results.append((v, cond, eff_pct))
    return results

v_range = np.linspace(0.1, 0.6, 6)
df_results = simulate_device_efficiency(v_range)

smiles_interface = "C1(C2C(C1)O[Si](O2)(O)O)=C" 
print(f"\nInterface Molecule SMILES: {smiles_interface}")

def simulate_spiking_threshold():
    threshold_mv = -55.0
    leak_conductance = 10.0
    return f"Neuron adaptation configured at {threshold_mv} mV with {leak_conductance} nS leak."

print(simulate_spiking_threshold())