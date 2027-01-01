import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# 1. Molecule: Degradation site scaffold (SMILES)
# Representing a simplified functionalized catalytic porphyrin core
smiles = "C1=C(C=C2C=C3C(=C4C(=C1)C=C)N=C4C=C)N=C2C=C3"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# 2. Spiking Node: Adaptation dynamics
def simulate_neural_filter(input_flux):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(100, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = input_flux
    mon = SpikeMonitor(G)
    run(100*ms)
    return mon.num_spikes

# 3. Energy conservation sweep: E_out <= E_in
results = []
flux_levels = np.linspace(0.5, 5.0, 6)
for f in flux_levels:
    spikes = simulate_neural_filter(f)
    # E_out = (spikes * pulse_energy) / system_resistance
    e_out = (spikes * 0.012) 
    e_in = f * 0.5 
    efficiency = min(e_out / (e_in + 1e-6), 0.94)
    results.append([f, spikes, e_in, e_out, efficiency, e_out <= e_in])

df = pd.DataFrame(results, columns=["Flux_In", "Spikes", "E_In", "E_Out", "Efficiency", "Valid"])
print(df.to_string(index=False))