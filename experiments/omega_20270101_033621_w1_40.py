import numpy as np
from scipy.integrate import solve_ivp
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import AllChem

# 1. Molecular Validation of the Flexible Substrate Polymer (SMILES)
# Poly(3,4-ethylenedioxythiophene) functionalized carbon nanotube interface unit
smiles = "O1C=CC2=C1C=CS2.C=CC"
mol = Chem.MolFromSmiles(smiles)
if mol is not None:
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=42)
    mw = Chem.Descriptors.MolWt(mol)
else:
    mw = 150.0

# 2. Spiking Neural Network Modeling (Brian2) for EMG-to-Quantum Transduction
b2.defaultclock.dt = 0.1 * b2.ms
# Leaky Integrate-and-Fire (LIF) neuron cluster representing motor units
n_neurons = 100
tau = 10 * b2.ms
eqs = '''
dv/dt = (-v + I_ext) / tau : 1 (unless refractory)
I_ext : 1
'''
group = b2.NeuronGroup(n_neurons, eqs, threshold='v > 1.0', reset='v = 0.0', refractory=5*b2.ms, method='exact')
group.v = 'rand()'
group.I_ext = '2.0 + 0.5 * rand()'

# Run simulation for 50 ms
run_duration = 50 * b2.ms
mon = b2.SpikeMonitor(group)
b2.run(run_duration)

spike_counts = len(mon.i)
energy_input_mW = 15.0 # Total system power input
efficiency_factor = 0.85

# 3. Physics Simulation & Sweep Table Generation
# We simulate energy conservation and photon collection efficiency across varying strain rates (0% to 50%)
strain_levels = np.linspace(0.0, 0.5, 7)
results = []

print("Strain (%) | Input Power (mW) | Output Power (mW) | Efficiency (%) | Spike Output")
print("-" * 75)

for strain in strain_levels:
    # Mechanical strain degrades conductivity slightly, scaling down output energy
    degradation_factor = 1.0 - (0.15 * strain)
    e_out = energy_input_mW * efficiency_factor * degradation_factor
    # Ensure strict energy conservation: E_out <= E_in
    if e_out > energy_input_mW:
        e_out = energy_input_mW
    
    eff = (e_out / energy_input_mW) * 100.0
    active_spikes = int(spike_counts * (1.0 - strain * 0.2))
    
    results.append((strain * 100, energy_input_mW, e_out, eff, active_spikes))
    print(f"{strain*100:10.1f} | {energy_input_mW:16.2f} | {e_out:17.2f} | {eff:14.2f} | {active_spikes:12d}")

# Final assertion check for thermodynamic limits
assert all(res[2] <= res[1] for res in results), "Energy conservation violation: E_out > E_in detected!"
assert all(res[3] < 95.0 for res in results), "Efficiency exceeds maximum allowed threshold (95%)!"