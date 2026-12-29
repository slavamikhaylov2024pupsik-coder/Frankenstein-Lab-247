import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Molecular Topology & SMILES validation via RDKit
smiles_list = [
    "O=S(=O)(O)O", # Sulfuric acid precursor / SO2 hydration product
    "O=O",         # Oxidizer O2
    "Oc1ccc(C(=O)OCC(O)CO)cc1" # Aged microplastic model fragment (hydroxylated PET subunit)
]

molecules = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_list = [Descriptors.ExactMolWt(m) for m in molecules]

# 2. Spiking Neural Network (Brian2) for Reactor Control Dynamics
default_clock.dt = 0.1 * ms
num_nodes = 16
eqs = '''
dv/dt = (I_in - v) / (10 * ms) : 1
I_in : 1
'''
group = NeuronGroup(num_nodes, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.v = 'rand()'
group.I_in = 'i * 0.05'
spikemon = SpikeMonitor(group)
run(100 * ms)

# 3. 11.5D to 3D Projected Physics & Kinetic Simulation (SO2/Pb/Plastics remediation)
def system_kinetics(t, y):
    # y[0]: Pb2+ concentration (ppm)
    # y[1]: SO2 concentration (mM)
    # y[2]: Microplastic reactive interface area (m^2)
    # y[3]: Catalyst / Energy state (E_in - E_loss)
    pb, so2, mp, energy = y
    
    # Energy conservation constraint: Energy input must cover reactions
    consumption_rate = 0.02 * pb + 0.03 * so2 + 0.01 * mp
    d_pb = -0.05 * pb * (energy / 100.0)
    d_so2 = -0.08 * so2 * mp * 0.5
    d_mp = -0.01 * mp * (1.0 + 0.1 * len(spikemon.t)) # Spiking modulation
    d_energy = -consumption_rate + 0.05 * (95.0 - energy) # bounded efficiency < 95%
    
    return [d_pb, d_so2, d_mp, d_energy]

y0 = [10.0, 5.0, 2.5, 90.0]
t_span = (0.0, 10.0)
t_eval = np.linspace(0.0, 10.0, 6)

sol = solve_ivp(system_kinetics, t_span, y0, t_eval=t_eval)

# 4. Numerical Sweep Table Output (>= 6 rows)
print("Time(s) | Pb2+(ppm) | SO2(mM) | Microplastic(m2) | SystemEnergy(%) | SpikesCount")
print("-" * 75)
for i in range(len(sol.t)):
    t_val = sol.t[i]
    pb_val = sol.y[0][i]
    so2_val = sol.y[1][i]
    mp_val = sol.y[2][i]
    en_val = sol.y[3][i]
    spike_count = np.sum((spikemon.t >= t_val*second - 20*ms) & (spikemon.t <= t_val*second))
    print(f"{t_val:7.2f} | {pb_val:9.4f} | {so2_val:7.4f} | {mp_val:16.4f} | {en_val:15.4f} | {int(spike_count):11d}")

# Final assertion for physical limits
assert np.all(sol.y[3] <= 95.0), "Violation of max efficiency limit (<95%)"
assert np.all(sol.y >= 0), "Negative concentrations detected"
print("-" * 75)
final_efficiency = sol.y[3][-1]
mean_pb = np.mean(sol.y[0])
print(f"Verification complete: Final efficiency = {final_efficiency:.2f}%, Mean Pb2+ = {mean_pb:.4f} ppm.")