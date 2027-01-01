import numpy as np
import pandas as pd
from brian2 import *

# Constant: Max efficiency constraint (95%)
EFFICIENCY_LIMIT = 0.95

def simulate_entropic_neuron(input_signal, decay_rate):
    """
    Simulates a neuron where signal propagation is coupled to 
    the degradation rate of the substrate.
    """
    # E_out = (Input * Efficiency) - Degradation_Cost
    # Constraints: E_out <= E_in
    energy_in = input_signal
    degradation_loss = input_signal * decay_rate
    energy_out = (energy_in - degradation_loss) * EFFICIENCY_LIMIT
    return energy_out

# Parameters sweep
input_powers = np.linspace(10.0, 100.0, 6)
decay_rates = np.linspace(0.01, 0.05, 6)

results = []
for p_in, d_rate in zip(input_powers, decay_rates):
    p_out = simulate_entropic_neuron(p_in, d_rate)
    efficiency = p_out / p_in
    results.append({
        "Input_Power": p_in,
        "Decay_Rate": d_rate,
        "Output_Power": p_out,
        "Efficiency": efficiency,
        "Stable": efficiency <= EFFICIENCY_LIMIT
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))

# SMILES representation of the self-degrading conductive polymer base
# Poly(3,4-ethylenedioxythiophene) functionalized with labile crosslinkers
smiles_base = "C1=C(SC=C1OCCN)C2=C(SC=C2OCCN)C"
print(f"\nMolecular_Base_SMILES: {smiles_base}")