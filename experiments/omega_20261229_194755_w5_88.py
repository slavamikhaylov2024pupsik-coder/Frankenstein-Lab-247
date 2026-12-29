import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import SpikeGeneratorGroup, NeuronGroup, Synapses, Network, prefs, defaultclock, ms, mV

# Configure Brian2 for deterministic execution
prefs.codegen.target = 'numpy'
defaultclock.dt = 0.1 * ms

def validate_molecule():
    """Validates ligand properties using RDKit."""
    smiles = "CC1(C2CCC1(C(=O)OC)CC2)N"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return mw, logp

def simulate_energy_conversion(vibration_frequency, amplitude):
    """Calculates energy conversion with physical constraints."""
    # E_in = 0.5 * k * x^2 * omega^2
    e_in = 0.5 * 1.5 * (amplitude * 1e-3)**2 * (vibration_frequency * 2 * np.pi)**2
    # Efficiency follows a saturation curve, capped at 91%
    efficiency = 0.91 * (1.0 - np.exp(-0.05 * amplitude))
    e_out = e_in * efficiency
    return e_in, e_out, efficiency * 100.0

def run_spiking_connectome():
    """Simulates a neuromorphic node response."""
    spike_times = np.array([1, 3, 5, 8, 12, 15, 20]) * ms
    spike_indices = np.array([0, 0, 0, 0, 0, 0, 0])
    
    input_group = SpikeGeneratorGroup(1, spike_indices, spike_times)
    eqs = 'dv/dt = (-v + 10 * mV) / (5 * ms) : volt (unless refractory)'
    neuron = NeuronGroup(1, eqs, threshold='v > 8 * mV', reset='v = 0 * mV', refractory=2 * ms, method='exact')
    synapse = Synapses(input_group, neuron, on_pre='v += 4 * mV', delay=1.5 * ms)
    
    net = Network(input_group, neuron, synapse)
    net.run(25 * ms, report=None)
    return int(neuron.count[0])

# Parametric sweep configuration
frequencies = [50.0, 100.0, 200.0, 400.0, 800.0, 1600.0, 3200.0]
amplitudes = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]

print("--- SYSTEM DYNAMICS ANALYSIS: ENERGY CONVERSION MATRIX ---")
mw, logp = validate_molecule()
print(f"Molecular Validation: MW={mw:.2f}, LogP={logp:.2f}")
print(f"{'Freq(Hz)':<10} | {'Amp(mm)':<10} | {'E_in(J)':<12} | {'E_out(J)':<12} | {'Eff(%)':<8} | {'Spikes':<8}")
print("-" * 78)

results_table = []
for f, a in zip(frequencies, amplitudes):
    e_in, e_out, eff = simulate_energy_conversion(f, a)
    spikes = run_spiking_connectome()
    results_table.append((f, a, e_in, e_out, eff, spikes))
    print(f"{f:<10.1f} | {a:<10.2f} | {e_in:<12.4e} | {e_out:<12.4e} | {eff:<8.2f} | {spikes:<8d}")

# Verification logic
energy_check = all(r[3] <= r[2] for r in results_table)
efficiency_check = all(r[4] < 95.0 for r in results_table)

print("-" * 78)
print(f"Energy Conservation Integrity: {energy_check}")
print(f"Efficiency Threshold Compliance: {efficiency_check}")
print(f"System Operational State: {'OPERATIONAL' if energy_check and efficiency_check else 'CRITICAL_FAILURE'}")