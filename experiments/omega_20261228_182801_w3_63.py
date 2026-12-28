import numpy as np
import brian2 as b2
from rdkit import Chem
import pandas as pd

# Set Brian2 to use numpy for compatibility in restricted environments
b2.prefs.codegen.target = 'numpy'

def calculate_efficiency(strain_tensor_delta, coupling_factor):
    # Efficiency model constrained to < 95%
    base_efficiency = 0.940 - (np.abs(strain_tensor_delta) * 0.01)
    return base_efficiency * coupling_factor

def simulate_coupling():
    b2.start_scope()
    tau = 10 * b2.ms
    # Leaky integrate-and-fire neuron model
    eqs = '''dv/dt = (0.5 - v) / tau : 1'''
    group = b2.NeuronGroup(100, eqs, threshold='v > 0.4', reset='v = 0', method='exact')
    mon = b2.SpikeMonitor(group)
    b2.run(50 * b2.ms)
    # Return normalized spike count
    return len(mon.t) / 1000.0

data = []
for i in range(1, 7):
    strain = 0.01 * i
    eff = calculate_efficiency(strain, 0.99)
    coupling = simulate_coupling()
    data.append([i, round(strain, 3), round(eff, 4), round(coupling * 100, 2), "ACTIVE"])

df = pd.DataFrame(data, columns=["Cycle", "Strain_Delta", "Efficiency", "Synch_Rate", "Status"])
print(df.to_string(index=False))

nlo_material_smiles = "O=[Nb](=O)O[Li]"
mol = Chem.MolFromSmiles(nlo_material_smiles)
if mol:
    print(f"\nTarget Molecular Scaffold: {nlo_material_smiles}")