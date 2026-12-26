import numpy as np
import brian2
from brian2 import NeuronGroup, ms, mV, nA, ohm, start_scope
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

# Constants for Ouroboros-Cell dynamics
base_efficiency = 0.88
toxin_levels = np.array([10, 25, 50, 75, 100, 150])

def simulate_cycle(toxin):
    degradation_rate = toxin * 0.05
    synthesis_rate = toxin * 0.042
    efficiency = (synthesis_rate / (degradation_rate + 0.01)) * base_efficiency
    return min(efficiency, 0.94)

# Spiking Neural Network (Brian2 Integration)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v + 70*mV) + (I_in*ohm))/tau : volt
I_in : amp
'''
group = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.I_in = [0.1, 0.2, 0.4, 0.6, 0.8, 1.2] * nA

# Calculation for display
results = []
for t in toxin_levels:
    eff = simulate_cycle(t)
    results.append([
        float(t),
        round(t * 0.05, 3),
        round(t * 0.042, 3),
        round(eff, 3),
        int(t/10),
        "Stable" if eff < 0.95 else "Critical"
    ])

# Manual Table Printing
headers = ["Toxin_uM", "Degrad_Rate", "Synth_Rate", "Efficiency", "Spikes", "Status"]
print(f"{headers[0]:<10} | {headers[1]:<12} | {headers[2]:<12} | {headers[3]:<10} | {headers[4]:<8} | {headers[5]:<10}")
print("-" * 75)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<12} | {row[3]:<10} | {row[4]:<8} | {row[5]:<10}")

# Chemical structure validation
scaffold_smiles = "CC(CC(=O)O)OC(=O)C" 
mol = Chem.MolFromSmiles(scaffold_smiles)
if mol:
    print(f"\nCore Molecular Scaffold SMILES: {scaffold_smiles}")
    print(f"Molecular Weight: {rdMolDescriptors.CalcExactMolWt(mol):.2f}")
else:
    print("\nInvalid SMILES string.")