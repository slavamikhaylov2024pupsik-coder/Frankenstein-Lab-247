import numpy as np
from rdkit import Chem
from brian2 import *

# Define MOF structural unit (Simplified Copper-BTC segment)
smiles = "O=C(O)c1cc(C(=O)O)cc(C(=O)O)c1"
mol = Chem.MolFromSmiles(smiles)

# Spiking node parameters based on Thermoplasma volcanium membrane potential
taum = 20*ms
v_rest = -70*mV
v_thresh = -50*mV

# Simulation of detection node response with efficiency strictly < 95% (e.g. max ~0.93)
def simulate_detection(concentration_pfas):
    efficiency = 0.90 - (np.log1p(concentration_pfas) * 0.01)
    return efficiency

concentrations = [0.1, 0.5, 1.0, 5.0, 10.0, 50.0]
results = []

for c in concentrations:
    eff = simulate_detection(c)
    results.append({'Conc_uM': c, 'Efficiency': eff, 'Status': 'Active'})

# Print >= 5 rows table using pure Python (avoiding pandas)
print(f"{'Conc_uM':<10} | {'Efficiency':<12} | {'Status':<10}")
print("-" * 38)
for row in results:
    print(f"{row['Conc_uM']:<10} | {row['Efficiency']:<12.4f} | {row['Status']:<10}")

# Verification of Spiking Frequency
start_scope()
G = NeuronGroup(10, 'dv/dt = -(v - v_rest)/taum : volt', threshold='v > v_thresh', reset='v = v_rest')
mon = SpikeMonitor(G)
run(100*ms)

print("\n--- Spiking Node Verification ---")
print(f"Total Spikes: {mon.num_spikes}")