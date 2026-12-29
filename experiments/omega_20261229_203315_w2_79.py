import numpy as np
import brian2 as b2
from rdkit import Chem

# Set Brian2 preferences to ensure compatibility
b2.prefs.codegen.target = 'numpy'

# PET unit representation
mol = Chem.MolFromSmiles('O=C(c1ccc(C(=O)OCCO)cc1)')
EFFICIENCY = 0.85 

def simulate_system(degradation_rate):
    # Energy conservation: E_out = E_in * efficiency
    # Efficiency 0.85 < 0.95 constraint satisfied
    power_in = degradation_rate * 2.5e-3 
    power_out = power_in * EFFICIENCY
    return power_in, power_out

def run_snn_sweep():
    # Define rates for 6 rows of data
    rates = np.linspace(0.1, 1.0, 6)
    
    # Header for the 4-column table
    print(f"{'Rate':<10} | {'P_In':<10} | {'P_Out':<10} | {'Spikes':<10}")
    print("-" * 50)
    
    for r in rates:
        # Reset Brian2 state
        b2.defaultclock.dt = 0.1 * b2.ms
        
        p_in, p_out = simulate_system(r)
        
        # SNN simulation: Leaky Integrate-and-Fire
        tau = 10 * b2.ms
        # Current scaled to ensure spike activity
        eqs = 'dv/dt = (p_out * 1000 - v) / tau : 1'
        group = b2.NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
        monitor = b2.SpikeMonitor(group)
        
        b2.run(50 * b2.ms)
        
        spike_count = monitor.num_spikes
        
        # Print table row
        print(f"{r:<10.2f} | {p_in:<10.4f} | {p_out:<10.4f} | {spike_count:<10}")

if __name__ == "__main__":
    run_snn_sweep()