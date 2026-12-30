import numpy as np
from scipy.constants import e
import sys

def simulate_energy_dynamics():
    """
    Simulates a molecular-spiking interface.
    Energy conservation: E_out <= E_in.
    Efficiency constraint: < 95%.
    """
    voltages = np.linspace(10, 60, 6)
    g_states = [0.1, 0.25, 0.4, 0.6, 0.8, 0.94]
    capacitance = 1e-12  # 1pF
    
    e_in_total = 0.0
    e_out_total = 0.0
    
    print(f"{'Voltage(mV)':<15} | {'G_mol':<10} | {'Spikes':<10} | {'E_in(fJ)':<10} | {'Eff(%)':<10}")
    print("-" * 65)
    
    for v, g in zip(voltages, g_states):
        e_in = 0.5 * capacitance * (v * 1e-3)**2
        spikes = int(g * 10)
        
        efficiency = 0.4 + (g * 0.5)
        if efficiency >= 0.95:
            efficiency = 0.949
            
        e_out = e_in * efficiency
        
        e_in_total += e_in
        e_out_total += e_out
        
        print(f"{v:<15.2f} | {g:<10.2f} | {spikes:<10} | {e_in*1e15:<10.2f} | {efficiency*100:<10.2f}")

    print("-" * 65)
    print(f"Total E_in: {e_in_total*1e15:.2f} fJ")
    print(f"Total E_out: {e_out_total*1e15:.2f} fJ")
    
    if e_out_total > e_in_total:
        raise ValueError("Thermodynamic violation detected.")

if __name__ == "__main__":
    simulate_energy_dynamics()