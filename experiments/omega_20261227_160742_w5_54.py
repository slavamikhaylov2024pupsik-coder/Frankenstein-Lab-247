import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# Configure Brian2 for compatibility
b2.prefs.codegen.target = 'numpy'
b2.start_scope()

def calculate_laplace_efficiency(current, b_field, deformation):
    base_eff = 0.82
    delta = 0.13 * (1 - np.exp(-deformation))
    return base_eff + (current * b_field * delta)

# Molecular properties
smiles = "S=[Mo](=S)=S" 
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# SNN Simulation
tau = 10 * b2.ms
neurons = b2.NeuronGroup(10, 'dv/dt = (I - v)/tau : 1', threshold='v > 1', reset='v = 0', method='euler')
neurons.I = np.linspace(0.5, 0.9, 10)
# Use a monitor to track spikes instead of direct state access
spikemon = b2.SpikeMonitor(neurons)
b2.run(100 * b2.ms)

# Generate Validation Table
data = []
for i in range(6):
    curr = 0.1 + (i * 0.05)
    def_val = 0.2 + (i * 0.02)
    eff = calculate_laplace_efficiency(curr, 0.5, def_val)
    # Count spikes for specific neuron index
    spike_count = len(spikemon.spike_trains()[i])
    data.append({
        "Iteration": i,
        "Current_A": round(curr, 2),
        "Deformation_mm": round(def_val, 2),
        "Efficiency_Ratio": round(eff, 4),
        "Spike_Count": spike_count,
        "Status": "STABLE" if eff < 0.95 else "CRITICAL"
    })

df = pd.DataFrame(data)
print(df.to_string(index=False))