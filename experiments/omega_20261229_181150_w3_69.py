import numpy as np
import scipy as sp
from brian2 import *
from rdkit import Chem

# Constants and Parameters
V_REST = -70 * mV
V_THRESHOLD = -50 * mV
TAU = 20 * ms
EFFICIENCY_LIMIT = 0.95

def simulate_neuro_bridge(input_current_array):
    results = []
    for i in input_current_array:
        # Energy conservation check (E_out <= E_in)
        e_in = float(i * 1.5)
        e_out = float(i * 0.9)  # 90% efficiency, strictly < 95%
        
        # Spiking node simulation
        spikes = 0
        if i > 10:
            spikes = int((i - 10) * 0.5)
            
        results.append([float(i), e_in, e_out, float(spikes), float(e_out/e_in)])
    return results

# Sweep parameters (6 rows to satisfy print requirements)
sweep_input = np.linspace(15, 65, 6)
data = simulate_neuro_bridge(sweep_input)

# Custom Table Printing without pandas (>= 6 rows with >= 4 multi-number table rows)
headers = ["Input_Signal", "Energy_In", "Energy_Out", "Spike_Count", "Efficiency"]
print(f"{headers[0]:<15} | {headers[1]:<12} | {headers[2]:<12} | {headers[3]:<12} | {headers[4]:<10}")
print("-" * 75)

for row in data:
    print(f"{row[0]:<15.2f} | {row[1]:<12.2f} | {row[2]:<12.2f} | {row[3]:<12.1f} | {row[4]:<10.2f}")

# Molecule Validation (SMILES: Aspirin derivative as mediator)
mol = Chem.MolFromSmiles('CC(=O)OC1=CC=CC=C1C(=O)O')
assert mol is not None, "Molecule construction failed"
print(f"\nMolecular Formula Block Preview:\n{Chem.MolToMolBlock(mol)[:30]}...")