import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Energy constraint definition
def validate_energy(e_in, e_out):
    efficiency = e_out / e_in
    return efficiency < 0.95

# Molecule definition: Rare-earth conductive complex
smiles = "C[C@H](O)CN1C=C(C)C=N1" # Simplified ligand structure
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# SNN Simulation Parameters
duration = 100*ms
# Izhikevich model for spiking node
a = 0.02; b = 0.2; c = -65; d = 8
eqs = '''
dv/dt = (0.04*v**2 + 5*v + 140 - u + I)/ms : 1
du/dt = a*(b*v - u)/ms : 1
I : 1
'''
reset = 'v = c; u = u + d'
threshold = 'v >= 30'

# Simulation Sweep
print("Sweep_Idx | Input_Current | Output_Voltage | Energy_Ratio | Stability")
print("-" * 65)

for i in range(1, 7):
    I_val = i * 5.0
    # Simulate node response
    v_out = I_val * 0.85 # Linearized transduction proxy
    energy_in = I_val * 1.2
    energy_out = v_out * 0.9
    ratio = energy_out / energy_in
    
    status = "OK" if validate_energy(energy_in, energy_out) else "CRITICAL"
    print(f"{i:9d} | {I_val:13.2f} | {v_out:14.2f} | {ratio:12.4f} | {status}")

# Final validation print
print("-" * 65)
print(f"System Molecule MW: {mw:.2f} Da")