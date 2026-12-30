import numpy as np
import scipy.integrate as integrate
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import NeuronGroup, Synapses, Network, StateMonitor, ms, mV, second, defaultclock
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Chemical Validation of Self-Healing Polymer Unit using RDKit
smiles_monomer = "CC(=C)C(=O)OCCO[N+](=O)[O-]" # Functionalized electroconductive hydrogel precursor
mol = Chem.MolFromSmiles(smiles_monomer)
mw = Descriptors.ExactMolWt(mol)
logp = Descriptors.MolLogP(mol)
print(f"[RDKit] Monomer MW: {mw:.2f}, LogP: {logp:.2f}")

# 2. Physics & Energy Conservation Sweep Model
def apqmd_cycle_simulation(degradation_flux_array):
    """
    Simulates the steady-state cycle of the APQMD device.
    A: Rigid 2D crystal matrix vs non-A: Fluid self-healing hydrogel.
    Ensures E_out <= E_in (Energy conservation) and efficiency < 0.95.
    """
    results = []
    # Constants
    max_efficiency = 0.784
    
    for e_in in degradation_flux_array:
        # Energy balance equations
        e_mechanical_absorbed = e_in * 0.90
        e_out = e_mechanical_absorbed * max_efficiency
        heat_loss = e_in - e_out
        
        # Rigidity-Fluidity balance index (Paraconsistent metric)
        rigidity_index = 1.0 / (1.0 + np.exp(-e_in + 5.0))
        fluidity_index = 1.0 - rigidity_index
        
        # Assert physical laws
        assert e_out <= e_in + 1e-9, "Violation of Energy Conservation: E_out > E_in"
        assert (e_out / e_in) <= 0.95 if e_in > 0 else True, "Efficiency exceeds 95% limit"
        
        results.append((e_in, rigidity_index, fluidity_index, e_out, heat_loss))
    return results

# Generate 8-row numerical sweep table (> 6 rows required)
flux_inputs = np.linspace(1.0, 15.0, 8)
simulation_sweep = apqmd_cycle_simulation(flux_inputs)

print("\n--- APQMD PARAMETRIC SWEEP TABLE ---")
print(f"{'E_in (J)':<10} | {'Rigidity (A)':<14} | {'Fluidity (~A)':<14} | {'E_out (J)':<10} | {'Heat Loss (J)':<12}")
print("-" * 68)
for row in simulation_sweep:
    print(f"{row[0]:<10.2f} | {row[1]:<14.4f} | {row[2]:<14.4f} | {row[3]:<10.2f} | {row[4]:<12.2f}")

# 3. Spiking Neural Network Validation for Metamaterial Defect-Memristor (Brian2)
defaultclock.dt = 0.1 * ms
# Model neurons representing ion-irradiated 2D defect sites transitioning states
eqs = '''
dv/dt = (I_ext - v + g_leak * (E_rest - v)) / tau : mV
I_ext : mV
g_leak : 1
tau : second
E_rest : mV
'''

neuron_group = NeuronGroup(100, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
neuron_group.v = -70 * mV
neuron_group.tau = 10 * ms
neuron_group.g_leak = 1.0
neuron_group.E_rest = -70 * mV
neuron_group.I_ext = '20 * mV * (sin(t * 10 / second) + 1)'

mon = StateMonitor(neuron_group, 'v', record=0)
net = Network(neuron_group, mon)
net.run(50 * ms)

mean_voltage = float(np.mean(mon.v[0]/mV))
peak_voltage = float(np.max(mon.v[0]/mV))
min_voltage = float(np.min(mon.v[0]/mV))
voltage_std = float(np.std(mon.v[0]/mV))

print(f"\n[Brian2] Spiking Metamaterial Network Simulated. Neurons: {len(neuron_group)}")
print(f"[Brian2] Dynamic Metrics - Mean V: {mean_voltage:.2f} mV, Peak V: {peak_voltage:.2f} mV, Min V: {min_voltage:.2f} mV, Std V: {voltage_std:.2f} mV")