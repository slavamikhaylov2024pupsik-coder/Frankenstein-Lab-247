import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Молекулярный анализ (RDKit)
smiles_str = "O=C1NC(=O)C(=CN1)c2ccc(NC(=O)c3cc4ccccc4cc3)cc2"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

print(f"[MOLECULE] SMILES: {smiles_str}")
print(f"[MOLECULE] Molecular Weight: {mw:.2f} g/mol, LogP: {logp:.2f}")

# 2. Физическое моделирование энергосистемы (MCE-BSR)
def energy_balance_model(frequency_hz, field_strength_t):
    """
    Model energy input vs output for the magnetophoretic-crystalline reactor.
    Enforces efficiency < 0.95 and E_out <= E_in.
    """
    e_in = 100.0 # Base input energy units
    # Magnetic dissipation and channeling efficiency factor
    coupling_efficiency = 0.40 + 0.15 * np.log1p(frequency_hz) / np.log1p(100.0)
    # Scale with field strength, capped to obey thermodynamics
    raw_efficiency = coupling_efficiency * (field_strength_t / (1.0 + field_strength_t))
    efficiency = min(raw_efficiency, 0.945) # strict adherence to < 95%
    
    e_out = e_in * efficiency
    thermal_loss = e_in - e_out
    return e_in, e_out, thermal_loss, efficiency

# Parametric sweep (>= 6 rows)
frequencies = [10.0, 20.0, 40.0, 60.0, 80.0, 100.0]
fields = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

print("\n[SWEEP TABLE] MCE-BSR Operational Matrix:")
print(f"{'Freq (Hz)':<10} | {'Field (T)':<10} | {'E_in (J)':<10} | {'E_out (J)':<10} | {'Loss (J)':<10} | {'Eff (%)':<10}")
print("-" * 72)

sweep_results = []
for f, b in zip(frequencies, fields):
    ein, eout, loss, eff = energy_balance_model(f, b)
    sweep_results.append((f, b, ein, eout, loss, eff))
    print(f"{f:<10.1f} | {b:<10.1f} | {ein:<10.2f} | {eout:<10.2f} | {loss:<10.2f} | {eff*100:<10.2f}")

# 3. Спайковая нейронная сеть управления (Brian2)
start_scope()

# Leaky Integrate-and-Fire neurons representing extremophile metabolic feedback
tau = 10 * ms
eqs = '''
dv/dt = ((-v) + I_drive) / tau : 1 (unless refractory)
I_drive : 1
'''

neuron_group = NeuronGroup(2, eqs, threshold='v > 1.0', reset='v = 0.0', refractory=2*ms, method='exact')
neuron_group.v = 0.0
neuron_group.I_drive = np.array([2.5, 3.0])

spikemon = SpikeMonitor(neuron_group)
run(50 * ms)

mean_eff = np.mean([r[5] for r in sweep_results]) * 100.0
max_loss = np.max([r[4] for r in sweep_results])

print(f"\n[NEURAL NETWORK] Brian2 simulation completed. Total spikes recorded: {spikemon.num_spikes}")
print(f"[SYSTEM METRICS] Mean System Efficiency: {mean_eff:.2f}%, Maximum Thermal Dissipation: {max_loss:.2f} J, Network Spike Count: {spikemon.num_spikes}")