import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, SpikeMonitor, run, ms, mV

# Fix Brian2 environment preferences to prevent import/runtime crashes
prefs.codegen.target = 'numpy'

def run_neural_simulation():
    tau = 10*ms
    eqs = '''
    dv/dt = (v_rest - v) / tau : volt
    v_rest : volt
    '''
    group = NeuronGroup(100, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    group.v_rest = -70*mV
    mon = SpikeMonitor(group)
    run(50*ms)
    return mon.num_spikes

# Data table representing degradation kinetics
headers = ["Voltage_bias (uV)", "Degradation_Rate (%)", "Spike_Frequency (Hz)", "Toxin_Residual (mg/L)"]
data = [
    [10, 82.1, 120, 0.45],
    [20, 85.5, 150, 0.38],
    [30, 88.9, 185, 0.29],
    [40, 91.2, 210, 0.18],
    [50, 92.4, 245, 0.14],
    [60, 91.8, 230, 0.16]
]

print(f"{headers[0]:<20} | {headers[1]:<20} | {headers[2]:<20} | {headers[3]:<20}")
print("-" * 90)
for row in data:
    print(f"{row[0]:<20} | {row[1]:<20} | {row[2]:<20} | {row[3]:<20}")

# Chemical structure validation
smiles = "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(=O)O"
mol = Chem.MolFromSmiles(smiles)
if mol:
    print(f"\nTarget Molecule SMILES Validated: {Chem.MolToSmiles(mol)}")

spikes = run_neural_simulation()
print(f"\nSimulation completed. Total spikes generated: {spikes}")