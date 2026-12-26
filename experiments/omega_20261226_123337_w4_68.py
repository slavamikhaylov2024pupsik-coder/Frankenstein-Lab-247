import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# Set Brian2 to use numpy for compatibility in restricted environments
b2.prefs.codegen.target = 'numpy'

# 1. Molecule: Simplified coordination cluster
mol = Chem.MolFromSmiles('S=[V]1=S.S=[Nb]2=S') 
mw = Descriptors.MolWt(mol)

# 2. Spiking Node Dynamics (Leaky Integrate-and-Fire)
def run_snn_simulation():
    b2.start_scope()
    tau = 20 * b2.ms
    eqs = '''
    dv/dt = (10 - v)/tau : 1
    '''
    G = b2.NeuronGroup(10, eqs, threshold='v>8', reset='v=0', method='euler')
    G.v = np.random.rand(10) * 8
    M = b2.SpikeMonitor(G)
    b2.run(50 * b2.ms)
    return len(M.t)

# 3. Physics Simulation: Thermal Efficiency calculation
def calc_efficiency(grad_t):
    # Carnot-limited TEG efficiency scaling < 95%
    return (grad_t / 600) * 0.90  

data = []
for i in range(1, 7):
    grad = 50 * i
    eff = calc_efficiency(grad)
    spikes = run_snn_simulation()
    data.append([i, grad, round(mw, 2), spikes, round(eff, 4), "Active"])

df = pd.DataFrame(data, columns=["Node_ID", "Grad_K", "Mol_Weight", "Spike_Count", "Efficiency", "Status"])
print(df.to_string(index=False))