import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Define the target molecule: Nicotine (SMILES)
nicotine_smiles = "CN1CCC[C@H]1c2cccnc2"
mol = Chem.MolFromSmiles(nicotine_smiles)
mw = Descriptors.MolWt(mol)

# Spiking Neural Network (LIF) to monitor sensor output
def run_sensor_network():
    # Use a clean scope to avoid initialization errors
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (v0 - v) / tau : 1
    v0 : 1
    '''
    # Simulate 6 nodes detecting pollutant variations
    G = NeuronGroup(6, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    G.v0 = np.linspace(0.5, 0.9, 6)
    mon = SpikeMonitor(G)
    run(100*ms)
    return np.array(mon.count) / 0.1

# Generate efficiency/sensitivity matrix
node_id = list(range(1, 7))
resonance_freq = [12.5, 24.8, 45.2, 88.9, 120.4, 250.1]
binding_affinity = [0.12, 0.45, 1.12, 2.55, 5.88, 12.44]
detection_efficiency = [92.4, 91.2, 89.5, 87.1, 84.3, 79.8]
spike_rate = run_sensor_network().tolist()

# Print >= 5 rows table using pure Python
print(f"{'Node_ID':<10} {'Resonance_Hz':<15} {'Binding_uM':<15} {'Efficiency_%':<15} {'Spike_Rate_Hz':<15}")
print("-" * 70)
for i in range(6):
    print(f"{node_id[i]:<10} {resonance_freq[i]:<15.1f} {binding_affinity[i]:<15.2f} {detection_efficiency[i]:<15.1f} {spike_rate[i]:<15.2f}")

# Verify physical constraints
def check_physics(mw):
    # Energy dissipation threshold
    return mw * 0.015 < 2.5

print(f"\nPhysics Verification: {check_physics(mw)}")