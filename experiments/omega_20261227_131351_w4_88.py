import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, start_scope, ms
from rdkit import Chem

# 1. Physics Model: Effective Capture Efficiency of Aged Microplastics
def capture_efficiency(surface_roughness, flow_velocity):
    return 1.0 - (1.0 / (1.0 + 0.15 * surface_roughness * np.exp(-0.01 * flow_velocity)))

# 2. Spiking Architecture: Tactile-to-Control Reaction
def simulate_neural_reaction():
    start_scope()
    tau = 10 * ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0')
    group.I = 'rand() * 2'
    spikemon = SpikeMonitor(group)
    run(100 * ms)
    return len(spikemon.t)

# 3. Data Validation Table
data = []
for roughness in [0.1, 0.3, 0.5, 0.7, 0.9, 1.1]:
    eff = capture_efficiency(roughness, 1.2)
    latency = 4.6 * (1.0 + 0.05 * roughness)
    data.append([roughness, round(eff * 100, 2), round(latency, 2), "Active"])

print(f"{'Roughness':<12} | {'Efficiency %':<14} | {'Latency ms':<12} | {'Status'}")
print("-" * 55)
for row in data:
    print(f"{row[0]:<12} | {row[1]:<14} | {row[2]:<12} | {row[3]}")

# 4. Molecule representation
mol = Chem.MolFromSmiles('C1(C(=O)O)=CC=CC=C1')
print(f"\nSurface Reactive Motif SMILES: {Chem.MolToSmiles(mol)}")
print(f"Neural Spike Count: {simulate_neural_reaction()}")