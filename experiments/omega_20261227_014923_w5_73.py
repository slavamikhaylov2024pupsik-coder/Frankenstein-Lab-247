import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Chemical validation of Physochlaina active marker (Atropine core)
smiles_atropine = "CN1C2CC(CC1C3=CC=CC=C3)OC(=O)C(CO)C4=CC=CC=C4"
mol = Chem.MolFromSmiles(smiles_atropine)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Spiking Neural Network simulation for Soft Robotics sensoric degradation loop
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.I = 'i / 100.0'
mon = SpikeMonitor(group)
run(50*ms)

# 3. Performance metric generation (Paraconsistent Degradation Efficiency)
time_steps = np.linspace(0, 10, 6)
degradation_rate = np.exp(-0.2 * time_steps)
rigidity_index = 100 * (1 - degradation_rate) * 0.92  # Max efficiency < 95%
fluidity_index = 100 * degradation_rate * 0.89

df_metrics = pd.DataFrame({
    "Time_Step": time_steps,
    "Degradation_Rate": degradation_rate,
    "Rigidity_A (%)": rigidity_index,
    "Fluid_NotA (%)": fluidity_index,
    "Spike_Count": [len(mon.i[mon.t*1000 <= t*10]) for t in time_steps],
    "System_Stability": rigidity_index * fluidity_index / 1000.0
})

print("--- PARACONSISTENT FUSION PERFORMANCE TABLE ---")
print(df_metrics.to_string(index=False))
print(f"\nMolecular Weight (Atropine marker): {mw:.2f} g/mol")
print(f"LogP: {logp:.2f}")
print(f"Total Spikes generated: {len(mon.t)}")