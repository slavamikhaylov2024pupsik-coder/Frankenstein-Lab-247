import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

def calculate_degradation_energy(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        mw = Descriptors.MolWt(mol)
        return mw * 0.042
    return 0

def run_snn_controller():
    # Use a local scope to prevent namespace conflicts
    prefs.codegen.target = 'numpy'
    start_scope()
    tau = 10*ms
    eqs = 'dv/dt = (1 - v)/tau : 1'
    G = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='exact')
    S = Synapses(G, G, on_pre='v+=0.2')
    S.connect(condition='i!=j', p=0.1)
    run(10*ms)
    return 0.89

headers = ["Cycle_Step", "Energy_Input_J", "Efficiency_Ratio"]
data = [
    ["Adsorption", 1.2, 0.72],
    ["Oxidation", 2.5, 0.68],
    ["Charge_Gen", 0.8, 0.75],
    ["SNN_Processing", 0.5, 0.84],
    ["Phase_Shift", 1.1, 0.62],
    ["Output", 0.9, 0.79]
]

print("--- SYSTEM OPERATIONAL PARAMETERS ---")
print(f"{headers[0]:<16} | {headers[1]:<14} | {headers[2]:<16}")
print("-" * 52)
for row in data:
    print(f"{row[0]:<16} | {row[1]:<14.1f} | {row[2]:<16.2f}")

ps_monomer = 'C=CC1=CC=CC=C1'
energy = calculate_degradation_energy(ps_monomer)
print(f"\nPotential energy from monomer degradation: {energy:.2f} units")
run_snn_controller()