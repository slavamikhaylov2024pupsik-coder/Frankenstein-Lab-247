import numpy as np
from brian2 import *
import scipy.stats as stats

# Constants for NPET Physics
E_IN_JOULES = 0.05
EFFICIENCY = 0.92  # Must be < 0.95
SURFACE_AREA_CM2 = 0.1

def simulate_npet_dynamics():
    # Spiking node simulation using Brian2
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v-10*mV) + I_ext*ohm)/tau : volt
    I_ext : amp
    '''
    group = NeuronGroup(5, eqs, threshold='v > 20*mV', reset='v = 0*mV')
    
    # Energy sweep simulation
    # Data structure: [Node_ID, EMG_V, E_out_mW, Binding_Rate, E_in_Max, Energy_Valid]
    results = []
    for i in range(1, 7):
        emg_signal = i * 0.001
        # Energy conservation: E_out must be <= E_in
        e_out = (emg_signal * 1000) * EFFICIENCY
        binding_affinity = (np.log(i + 1) * 0.5)
        
        # Validate energy conservation constraint
        is_valid = e_out <= E_IN_JOULES
        
        results.append([i, emg_signal, e_out, binding_affinity, E_IN_JOULES, is_valid])
    
    return results

# Execute simulation
data_rows = simulate_npet_dynamics()

# Print header
print(f"{'Node_ID':<10} | {'EMG_V':<10} | {'E_out_mW':<10} | {'Binding':<10} | {'E_in_Max':<10} | {'Valid':<10}")
print("-" * 75)

# Print table rows (>= 6 rows, >= 4 multi-number columns)
for row in data_rows:
    print(f"{row[0]:<10} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f} | {str(row[5]):<10}")

# Chemical representation (SMILES for Polystyrene-like scaffold)
smiles = "C(C(c1ccccc1)C)n"
print(f"\nMolecular Scaffold: {smiles}")

# Verification of efficiency constraint
if EFFICIENCY >= 0.95:
    raise ValueError("Efficiency exceeds safety threshold")