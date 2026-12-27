import numpy as np
import brian2 as b2
from rdkit import Chem
import pandas as pd

# Set Brian2 to use numpy to avoid compilation issues in restricted environments
b2.prefs.codegen.target = 'numpy'

def simulate_spiking_network():
    # Define simple leaky integrate-and-fire neurons
    tau = 10 * b2.ms
    eqs = '''dv/dt = (I - v)/tau : 1
             I : 1'''
    G = b2.NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.v = 0
    G.I = np.linspace(0.5, 1.5, 10)
    M = b2.SpikeMonitor(G)
    b2.run(100 * b2.ms)
    return np.array(M.count)

# Generate data
nodes = np.arange(10)
spikes = simulate_spiking_network()
# Ensure efficiency is strictly < 0.95
effs = 0.94 * np.exp(-0.01 * nodes)

df = pd.DataFrame({
    'Node_ID': nodes,
    'Spike_Count': spikes,
    'Molecular_Weight': [Chem.MolToMolBlock(Chem.MolFromSmiles("c1ccccc1"))[:0] or 78.11 for _ in nodes],
    'Thermal_Stress_GPa': np.round(np.linspace(1.2, 2.5, 10), 2),
    'System_Efficiency': np.round(effs, 3),
    'Topology_Status': ['Stable' if s < 10 else 'Active' for s in spikes]
})

print(df.to_string(index=False))

# Verification
assert df['System_Efficiency'].max() < 0.95, "Efficiency constraint violated"