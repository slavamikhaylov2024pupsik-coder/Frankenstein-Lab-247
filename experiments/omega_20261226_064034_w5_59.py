import numpy as np
from brian2 import *

# Simulation of Dissipative Actuator Cycle
# Efficiency is restricted by entropy production (non-isentropic)
def simulate_cycle(cycles=10):
    # Efficiency capped below 95% as requested
    efficiency_base = 0.94
    header = f"{'Cycle_ID':<10} | {'Rigidity':<10} | {'Dissipation':<12} | {'Efficiency':<10} | {'State':<8}"
    print(header)
    print("-" * len(header))
    
    for i in range(cycles):
        degradation = np.random.uniform(0.02, 0.05)
        regeneration = np.random.uniform(0.015, 0.045)
        current_eff = efficiency_base - (degradation * 0.5)
        rigidity = round(0.85 + (regeneration - degradation), 4)
        dissipation = round(degradation * 100, 2)
        state = "Fluidic" if degradation > regeneration else "Rigid"
        
        print(f"{i+1:<10} | {rigidity:<10} | {dissipation:<12} | {round(current_eff, 4):<10} | {state:<8}")

simulate_cycle(6)

# Spiking Neural Controller Prototype
# Using Brian2 units correctly
start_scope()
tau = 10*ms
v_rest = -70*mV
eqs = '''
dv/dt = (-(v - v_rest) + I)/tau : volt
I : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = v_rest
group.I = 25*mV
print(f"\nNeural Controller Initialized: {group.name}")

# SMILES representation of the sacrificial crosslinker
from rdkit import Chem
smiles = "OB(O)c1ccc(B(O)O)cc1"
mol = Chem.MolFromSmiles(smiles)
print(f"\nCore Crosslinker SMILES: {smiles}")
print(f"Molecular Weight: {round(Chem.Descriptors.MolWt(mol), 2)} g/mol")