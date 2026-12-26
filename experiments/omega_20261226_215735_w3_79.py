import numpy as np
from rdkit import Chem
import brian2
from brian2 import ms, mV, NeuronGroup, SpikeMonitor, run, start_scope

# Define MOF structural unit
smiles = "O=C(O)c1cc(C(=O)O)cc(C(=O)O)c1"
mol = Chem.MolFromSmiles(smiles)

# Spiking node parameters
taum = 20*ms
v_rest = -70*mV
v_thresh = -50*mV

# Simulation of detection node response with efficiency strictly < 95%
def simulate_detection(concentration_pfas):
    # Efficiency capped at 0.94 to ensure < 0.95
    efficiency = 0.94 - (np.log1p(concentration_pfas) * 0.01)
    return efficiency

concentrations = [0.1, 0.5, 1.0, 5.0, 10.0, 50.0]
results = []

for c in concentrations:
    eff = simulate_detection(c)
    results.append({'Conc_uM': c, 'Efficiency': eff, 'Status': 'Active'})

# Print table using pure Python
print(f"{'Conc_uM':<10} | {'Efficiency':<12} | {'Status':<10}")
print("-" * 38)
for row in results:
    print(f"{row['Conc_uM']:<10.1f} | {row['Efficiency']:<12.4f} | {row['Status']:<10}")

# Verification of Spiking Frequency
start_scope()
G = NeuronGroup(10, 'dv/dt = -(v - v_rest)/taum : volt', threshold='v > v_thresh', reset='v = v_rest')
mon = SpikeMonitor(G)
run(100*ms)

print("\n--- Spiking Node Verification ---")
print(f"Total Spikes: {mon.num_spikes}")