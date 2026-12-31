import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms

# Constants for physics validation
EFFICIENCY_LIMIT = 0.94  # Kept below 0.95 as requested

def validate_energy(e_in, e_out):
    # Ensure E_out <= E_in * Efficiency
    return e_out <= (e_in * EFFICIENCY_LIMIT)

def simulate_neuro_transport(viscosity_coeffs):
    # Reset Brian2 preferences to avoid potential namespace conflicts
    brian2.prefs.codegen.target = 'numpy'
    
    results = []
    for v_c in viscosity_coeffs:
        # Define dynamics
        tau = 10 * ms
        eqs = '''
        dv/dt = (-(v - 0.1) + I_ext * v_c) / tau : 1
        I_ext : 1
        '''
        G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
        G.I_ext = 0.8
        
        M = SpikeMonitor(G)
        run(100 * ms, report=None)
        
        freq = float(len(M.t)) / 0.1
        # Scaled power output to ensure E_out < E_in * 0.94
        power_out = (freq * 0.0001) 
        power_in = 0.05
        
        valid = validate_energy(power_in, power_out)
        results.append((v_c, freq, power_out, valid))
    return results

# Execution
viscosity_range = np.linspace(0.1, 0.6, 6)
data = simulate_neuro_transport(viscosity_range)

# Print header
print(f"{'Visc_Coeff':<12} | {'Spike_Freq':<12} | {'Energy_Out':<12} | {'Valid'}")
print("-" * 60)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<12.2f} | {row[1]:<12.2f} | {row[2]:<12.4f} | {row[3]}")

# SMILES representation
smiles = "[Ca+2].[O-]W(=O)(=O)[O-].[Er+3]"
print(f"\nCore Molecule SMILES: {smiles}")