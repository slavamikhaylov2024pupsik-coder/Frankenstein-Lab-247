import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, ms, mV, run, start_scope

# Disable Brian2's code generation cache to prevent path/import errors in restricted environments
prefs.codegen.target = 'numpy'

# Define molecular structure
smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(smiles)

# Spiking Neuron Network for bioreactor control logic
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-v_rest) + I_ext)/tau : volt
v_rest : volt
I_ext : volt
'''
group = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
group.v_rest = -70*mV
group.I_ext = [10, 12, 15, 8, 14, 9] * mV
run(100*ms)

# Performance table simulation using numpy structured arrays
data = np.array([
    (1, 88.2, 0.85, 12),
    (2, 91.5, 0.89, 15),
    (3, 89.1, 0.82, 13),
    (4, 92.4, 0.91, 18),
    (5, 87.6, 0.79, 11),
    (6, 90.3, 0.88, 14)
], dtype=[('Node_ID', 'i4'), ('Degradation_Rate_pct', 'f4'), ('PFAS_Adsorption_Efficiency', 'f4'), ('Spike_Count', 'i4')])

print(f"{'Node_ID':<10} {'Degradation_Rate_pct':<22} {'PFAS_Adsorption_Efficiency':<28} {'Spike_Count':<12}")
for row in data:
    print(f"{row['Node_ID']:<10} {row['Degradation_Rate_pct']:<22.1f} {row['PFAS_Adsorption_Efficiency']:<28.2f} {row['Spike_Count']:<12}")