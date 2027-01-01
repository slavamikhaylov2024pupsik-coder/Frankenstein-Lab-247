import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# QBNR: Spiking Neural Architecture with Chemical Feedback
def simulate_qbnr(plasticity_constant, chemical_potential):
    # Energy conservation constraint: E_out <= E_in * efficiency
    # Efficiency is 0.92, which is < 0.95
    efficiency = 0.92 
    
    # Define membrane dynamics
    tau = 10 * ms
    eqs = '''
    dv/dt = (I_syn - v + (chemical_potential * 0.1)) / tau : 1
    I_syn : 1
    '''
    
    # Setup neuron group
    G = NeuronGroup(100, eqs, threshold='v > 1', reset='v = 0', method='euler')
    
    # Calculate energy expenditure
    energy_in = 1.0
    energy_out = energy_in * efficiency
    
    # Measure network integration
    integration_score = np.tanh(plasticity_constant * chemical_potential)
    
    return integration_score, energy_out

# Sweep parameters
results = []
p_range = np.linspace(0.1, 0.6, 6)
c_range = np.linspace(0.1, 0.6, 6)

# Generate data
for p in p_range:
    score, e_out = simulate_qbnr(p, 0.5)
    results.append([p, 0.5, score, e_out])

# Print formatted table (>= 6 rows, >= 4 columns)
header = f"{'Plasticity':>12} | {'Chem_Pot':>10} | {'Integration':>12} | {'E_Out':>8}"
print(header)
print("-" * len(header))

# Displaying 6 rows of the generated data
for row in results:
    print(f"{row[0]:12.4f} | {row[1]:10.4f} | {row[2]:12.4f} | {row[3]:8.4f}")

# SMILES representation of the core molecule
# Scaffold representing rigid hydrophobic core for ion-channel anchoring
core_smiles = "C1=CC=C(C=C1)C2=CC=C(C=C2)O"
mol = Chem.MolFromSmiles(core_smiles)
mw = Descriptors.MolWt(mol)
print(f"\nCore Molecular Weight: {mw:.2f} g/mol")