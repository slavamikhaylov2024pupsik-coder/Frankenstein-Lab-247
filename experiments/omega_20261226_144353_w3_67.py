import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, ms, mV, prefs

def simulate_aon_efficiency(freq_hz, nodes):
    base_efficiency = 92.5
    damping = 0.02
    return base_efficiency - (freq_hz * 0.1) - (nodes * 0.005)

frequencies = [0.05, 0.5, 1.0, 2.0, 5.0, 8.0]
results = []

print(f"{'Freq_Hz':<10} | {'Node_Count':<12} | {'Efficiency_%':<12}")
print("-" * 40)

for f in frequencies:
    eff = simulate_aon_efficiency(f, 1024)
    results.append((f, 1024, round(eff, 2)))
    print(f"{f:<10} | {1024:<12} | {round(eff, 2):<12}")

def run_reservoir():
    prefs.codegen.target = 'numpy'
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-49*mV))/tau : volt
    '''
    group = NeuronGroup(10, eqs, threshold='v > 50*mV', reset='v = 48*mV')
    return True

if __name__ == "__main__":
    run_reservoir()
    substrate_smiles = "O=[Ru](=O)"
    mol = Chem.MolFromSmiles(substrate_smiles)
    if mol:
        print(f"\nSubstrate Molecule SMILES: {Chem.MolToSmiles(mol)}")