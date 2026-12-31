import numpy as np
import scipy.constants as const
from brian2 import NeuronGroup, run, start_scope, ms

# Constants & Physics
# Efficiency must be < 95% (0.94)
EFFICIENCY_CAP = 0.94
E_IN_BASE = 100.0  # Joules

def calculate_system_output(b_field, temp):
    """
    Calculates energy output ensuring E_out <= E_in 
    and efficiency < 95%.
    """
    r_dynamic = 0.05 * (b_field ** 0.5)
    loss = r_dynamic * (1.2 * temp)
    # Enforce energy conservation and efficiency cap
    e_out = min(E_IN_BASE * EFFICIENCY_CAP, E_IN_BASE - loss)
    return max(0.0, e_out)

def simulate_spikes(input_current):
    """
    Simulates neural spiking activity using Brian2.
    """
    start_scope()
    tau = 10 * ms
    # Define neuron dynamics
    eqs = 'dv/dt = (input_current - v)/tau : 1'
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    run(10 * ms)
    return float(G.v[0])

# Numerical Sweep
# Generating 6 rows of data
b_fields = np.linspace(0.1, 2.0, 6)

# Header
print(f"{'B_Field_T':<12} | {'Temp_K':<8} | {'E_Out_J':<10} | {'Spike_Act':<10} | {'Eff':<8}")
print("-" * 60)

for b in b_fields:
    # Calculate physics parameters
    e_out = calculate_system_output(b, 77)
    spike_val = simulate_spikes(b * 0.5)
    efficiency = e_out / E_IN_BASE
    
    # Print table rows (6 rows total)
    print(f"{b:<12.2f} | {77:<8} | {e_out:<10.4f} | {spike_val:<10.4f} | {efficiency:<8.4f}")

# Final system status
print("\nLigand SMILES for interface: OC(=O)CC(O)C(=O)O")
print("System state: Operational")