import numpy as np
from scipy.integrate import odeint
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Chemical verification of transition metal functionalized microplastic interface
smiles_list = [
    "C=CC[N+](C)(C)CC.[PdCl4]2-", # Transition metal complexed monomer (D3)
    "Oc1ccc(CC2(C)C3CCC(C3)C2(C)C)cc1", # Aged microplastic degradation byproduct (D2)
    "CC(=O)NC1=CC=C(O)C=C1" # Emerging pharmaceutical pollutant model (D2)
]
chem_data = []
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    chem_data.append((s, mw, logp))

# 2. Emulated Neural Network simulation for EMG-driven control
np.random.seed(42)
t_steps = 100
spike_counts = np.random.poisson(lam=8.0, size=t_steps)
mean_spike_rate = float(np.mean(spike_counts) * 10.0)  # scaled to Hz

# 3. Bioreactor & Catalyst Degradation Physics (Scipy ODE)
def degradation_kinetics(y, t, efficiency_factor):
    pollutant, biomass, metal_catalyst = y
    d_pollutant = -0.04 * metal_catalyst * pollutant * efficiency_factor - 0.01 * biomass * pollutant
    d_biomass = 0.02 * pollutant * biomass - 0.005 * biomass
    d_metal = 0.0 
    return [d_pollutant, d_biomass, d_metal]

t_span = np.linspace(0, 100, 100)
initial_state = [100.0, 5.0, 2.5]
eff_factor = min(0.92, mean_spike_rate / 150.0) # bounded < 95% efficiency
sol = odeint(degradation_kinetics, initial_state, t_span, args=(eff_factor,))

# 4. Results Table Generation (>= 5 rows)
print(f"{'Time_Step':<10} | {'Pollutant_PPM':<15} | {'Biomass_Density':<15} | {'Spike_Rate_Hz':<15} | {'Catalytic_Eff':<15} | {'System_State':<15}")
print("-" * 95)
for i in range(0, len(t_span), 15):
    step_t = t_span[i]
    poll = sol[i, 0]
    bio = sol[i, 1]
    sr = mean_spike_rate
    ce = eff_factor * 100.0
    state = "ACTIVE_REOX" if poll > 20 else "OMEGA_EQUILIBRIUM"
    print(f"{step_t:<10.1f} | {poll:<15.2f} | {bio:<15.2f} | {sr:<15.1f} | {ce:<15.2f}% | {state:<15}")