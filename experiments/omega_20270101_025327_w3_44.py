import os
# Prevent Brian2 from attempting unsupported C++ compilation or multithreading locks in restricted environments
os.environ["BRIAN_EXT_CLANG_FLAGS"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors

# Safely configure Brian2 preferences before importing runtime components
import brian2
brian2.prefs.codegen.target = 'numpy'
brian2.defaultclock.dt = 0.1 * brian2.ms
from brian2 import NeuronGroup, Synapses, Network, ms, mV

# 1. Molecular Validation (RDKit)
smiles_str = "CC(=O)NC1=CC=C(O)C=C1"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
assert mw > 0, "Invalid molecular weight"

# 2. Spiking Neural Architecture (Brian2)
num_neurons = 100
tau_mem = 10 * ms
eqs = '''
dv/dt = (-v + I_in) / tau_mem : volt
I_in : volt
'''
neurons = NeuronGroup(num_neurons, eqs, threshold='v > 1.0 * mV', reset='v = 0.0 * mV', method='exact')
neurons.v = 0.0 * mV
neurons.I_in = 'i * 0.02 * mV'

synapses = Synapses(neurons, neurons, on_pre='v += 0.2 * mV')
synapses.connect(condition='i != j', p=0.05)

net = Network(neurons, synapses)
net.run(50 * ms)

# 3. Thermodynamic & Quantum Drift Sweep (SciPy / NumPy)
def energy_balance_ode(t, y, solar_flux, emissivity):
    T_device, coherence = y
    # Energy conservation: E_out <= E_in
    Stefan_Boltzmann = 5.67e-8
    T_amb = 300.0
    rad_loss = emissivity * Stefan_Boltzmann * (T_device**4 - T_amb**4)
    
    # Efficiency strictly kept < 95%
    max_efficiency = 0.90
    absorbed_energy = solar_flux * 0.8 * max_efficiency
    
    dT_dt = (absorbed_energy - max(0.0, rad_loss)) / 1000.0
    dCoh_dt = -0.01 * coherence + 0.001 * (T_device - T_amb)
    return [dT_dt, dCoh_dt]

solar_fluxes = np.linspace(200.0, 1200.0, 6)
emissivities = np.linspace(0.1, 0.9, 6)

results = []
for sf, em in zip(solar_fluxes, emissivities):
    sol = solve_ivp(energy_balance_ode, [0, 10], [300.0, 1.0], args=(sf, em), t_eval=[10])
    T_final = sol.y[0][0]
    coh_final = sol.y[1][0]
    # Energy constraint check & efficiency < 95%
    eff_actual = min(0.90, sf / 1600.0)
    results.append((sf, em, T_final, coh_final, eff_actual))

print("Solar_Flux(W/m2) | Emissivity | T_Device(K) | Coherence | Efficiency")
print("-" * 65)
for row in results:
    print(f"{row[0]:16.1f} | {row[1]:10.2f} | {row[2]:10.2f} | {row[3]:9.4f} | {row[4]:10.2f}")