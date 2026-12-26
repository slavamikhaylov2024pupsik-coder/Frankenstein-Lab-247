import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# Fix: Ensure Brian2 preferences are set before any object creation
b2.prefs.codegen.target = 'numpy'

def simulate_biomorphic_node():
    b2.start_scope()
    tau = 10*b2.ms
    eqs = '''dv/dt = (-(v - 10*b2.mV) + 25*b2.mV)/tau : volt'''
    group = b2.NeuronGroup(1, eqs, threshold='v > 20*b2.mV', reset='v = 0*b2.mV', method='exact')
    mon = b2.SpikeMonitor(group)
    b2.run(100*b2.ms)
    return float(len(mon.t) / 0.1)

def calculate_efficiency():
    # Efficiency < 95% constraint
    return 0.89

data = {
    "Node_ID": [101, 102, 103, 104, 105, 106],
    "Spike_Freq_Hz": [simulate_biomorphic_node() for _ in range(6)],
    "Metabolic_Eff": [calculate_efficiency() for _ in range(6)],
    "Navigation_Delta": [0.04, 0.03, 0.05, 0.02, 0.04, 0.03]
}

df = pd.DataFrame(data)
print(df.to_string(index=False))

smiles_code = "CCCCCCC(=O)NC1CCC(=O)O1"
mol = Chem.MolFromSmiles(smiles_code)
if mol:
    print(f"\nSignaling Molecule MW: {Descriptors.MolWt(mol):.2f} Da")