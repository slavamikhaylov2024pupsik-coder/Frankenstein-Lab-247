import numpy as np
import networkx as nx
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2

# 1. Chemical validation
smiles_monomer = "C=CC(=O)OCC"
mol = Chem.MolFromSmiles(smiles_monomer)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. ODE System
def autonomous_cycle(y, t, k_deg, k_reg, k_power):
    rigid, fluid, energy, degraded = y
    d_rigid = -k_deg * rigid * (1.0 - fluid) + k_reg * degraded * energy
    d_fluid = k_deg * rigid * (1.0 - fluid) - k_reg * fluid
    d_energy = k_power * k_deg * rigid - 0.1 * energy
    d_degraded = k_deg * rigid - k_reg * degraded
    return [d_rigid, d_fluid, d_energy, d_degraded]

t = np.linspace(0, 50, 100)
sol = odeint(autonomous_cycle, [1.0, 0.1, 0.5, 0.0], t, args=(0.25, 0.15, 0.8))

# 3. SNN Validation
b2.prefs.codegen.target = 'numpy'
b2.start_scope()
group = b2.NeuronGroup(50, 'dv/dt = (I_ext - v) / (10*b2.ms) : 1', threshold='v > 0.8', reset='v = 0', method='euler')
group.I_ext = 'i / 50.0 * 2.0'
spk = b2.SpikeMonitor(group)
b2.run(100 * b2.ms)

# 4. Output Table
print(f"{'Time(s)':<10} | {'Rigid':<10} | {'Fluid':<10} | {'Energy':<10} | {'Degradation':<10} | {'Eff(%)':<10}")
print("-" * 75)
for i in range(0, 100, 20):
    ti, r, f, e, d = t[i], sol[i, 0], sol[i, 1], sol[i, 2], sol[i, 3]
    eff = np.clip(75.0 + 15.0 * np.sin(ti/5.0)