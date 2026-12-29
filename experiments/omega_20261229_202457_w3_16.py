import numpy as np
from rdkit import Chem
from brian2 import *

# Define active molecule
tropane_smiles = "CN1[C@H]2CC[C@@H]1[C@@H](C[C@@H]2OC(=O)[C@H](CO)c3ccccc3)"
mol = Chem.MolFromSmiles(tropane_smiles)

# Parameters for acoustic-neural transducer
efficiency = 0.92
input_intensity = np.linspace(10, 60, 6) # mW/cm^2
acoustic_gain = 1.4 # Focusing factor
conversion_factor = 0.05 # Molecule-to-neuron coupling

def simulate_device(intensity):
    # E_out <= E_in * efficiency
    e_in = intensity * acoustic_gain
    e_out = e_in * efficiency
    spike_rate = e_out * conversion_factor
    return e_out, spike_rate

# Numerical sweep table
print(f"{'Input_mW':<12} | {'Acoustic_E_out':<15} | {'Spike_Rate_Hz':<15}")
print("-" * 45)

results = []
for p in input_intensity:
    e_out, rate = simulate_device(p)
    results.append((p, e_out, rate))
    print(f"{p:<12.2f} | {e_out:<15.2f} | {rate:<15.2f}")

# Verification of energy conservation
for p, e_out, rate in results:
    assert e_out <= p * efficiency, "Energy conservation violation"
    assert efficiency < 0.95, "Thermodynamic efficiency limit exceeded"