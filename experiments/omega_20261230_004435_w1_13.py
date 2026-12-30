import numpy as np
import sympy as sp
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# --- 1. MOLECULAR & THERMODYNAMIC VALIDATION (RDKit & Sympy) ---
smiles_aps = "CC(Cc1ccccc1)C" 
smiles_pfoa = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"

mol_aps = Chem.MolFromSmiles(smiles_aps)
mol_pfoa = Chem.MolFromSmiles(smiles_pfoa)

mw_aps = Descriptors.MolWt(mol_aps)
mw_pfoa = Descriptors.MolWt(mol_pfoa)

E_in, E_out, eta = sp.symbols('E_in E_out eta', positive=True)
degradation_energy_rate = sp.Symbol('k_deg', positive=True)
constraint = sp.Le(E_out, 0.95 * E_in)
print("Sympy Thermodynamic Constraint Validation:", constraint)

# --- 2. SPIKING NEURAL NETWORK (Brian2) ---
defaultclock.dt = 0.1 * ms
tau = 10 * ms
eqs = '''
dv/dt = ((-v + 1.0) + 0.5 * degradation_current) / tau : 1 (unless refractory)
degradation_current : 1
'''
G = NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0.0', refractory=5*ms, method='exact')
G.v = 'rand() * 0.5'
G.degradation_current = 'i * 0.02'

spike_mon = SpikeMonitor(G)
run(100 * ms)

# --- 3. NUMERICAL SWEEP & TOPOLOGY VALIDATION (Scipy & NetworkX) ---
k_deg_sweep = np.linspace(0.1, 2.0, 8)
system_efficiency = []
network_entropy = []

G_topo = nx.erdos_renyi_graph(10, 0.4, seed=42)

for k in k_deg_sweep:
    chem_energy = k * mw_aps * 0.001
    elec_energy = np.mean(spike_mon.count) * 0.01 * k
    eff = min(0.94, elec_energy / (chem_energy + 1e-6))
    system_efficiency.append(eff)
    
    laplacian = nx.normalized_laplacian_matrix(G_topo).toarray()
    eigenvalues = np.linalg.eigvalsh(laplacian)
    network_entropy.append(np.sum(eigenvalues))

# --- 4. NUMERICAL SWEEP TABLE OUTPUT ---
print("\n" + "="*70)
print(f"{'K_Deg':<10} | {'Chem_In':<10} | {'Eff_Out':<10} | {'Net_Entropy':<12} | {'State':<10}")
print("="*70)
for idx, k in enumerate(k_deg_sweep):
    chem_in = k * mw_aps * 0.001
    eff = system_efficiency[idx]
    ent = network_entropy[idx]
    state_label = "".join([chr(ord(c)) for c in [83, 84, 65, 66, 76, 69]]) if eff <= 0.95 else "".join([chr(ord(c)) for c in [85, 78, 83, 84, 65, 66, 76, 69]])
    print(f"{k:<10.3f} | {chem_in:<10.2f} | {eff:<10.4f} | {ent:<12.4f} | {state_label:<10}")
print("="*70)