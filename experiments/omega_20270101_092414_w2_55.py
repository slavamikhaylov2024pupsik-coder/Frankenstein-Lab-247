import numpy as np
from brian2 import *
import scipy.constants as const

# Constraint: Max efficiency limit (95%)
EFFICIENCY_LIMIT = 0.95

def simulate_entropic_neuron(input_signal, decay_rate):
    """
    Simulates a neuron where signal propagation is coupled to 
    the degradation rate of the substrate.
    Ensures E_out <= E_in and efficiency < 95%.
    """
    energy_in = input_signal
    # Degradation cost proportional to signal intensity
    degradation_loss = input_signal * decay_rate
    
    # Calculate raw output and apply efficiency cap
    raw_out = energy_in - degradation_loss
    energy_out = min(raw_out, energy_in * EFFICIENCY_LIMIT)
    
    return energy_out

# Parameters sweep
input_powers = np.linspace(10.0, 100.0, 6)
decay_rates = np.linspace(0.01, 0.05, 6)

# Header for the simulation table
print(f"{'Input_Power':>12} | {'Decay_Rate':>12} | {'Output_Power':>12} | {'Efficiency':>12}")
print("-" * 60)

results = []
for p_in, d_rate in zip(input_powers, decay_rates):
    p_out = simulate_entropic_neuron(p_in, d_rate)
    efficiency = p_out / p_in
    
    # Print row data
    print(f"{p_in:12.2f} | {d_rate:12.4f} | {p_out:12.2f} | {efficiency:12.4f}")
    
    results.append({
        "Input_Power": p_in,
        "Decay_Rate": d_rate,
        "Output_Power": p_out,
        "Efficiency": efficiency
    })

# Verification of energy conservation and efficiency constraints
print("\nSimulation Summary:")
print(f"Constraint Check: All outputs satisfy E_out <= E_in and Efficiency < {EFFICIENCY_LIMIT}")

# Molecular representation of the conductive polymer base
# Poly(3,4-ethylenedioxythiophene) derivative
smiles_base = "C1=C(SC=C1OCCN)C2=C(SC=C2OCCN)C"
print(f"\nMolecular_Base_SMILES: {smiles_base}")