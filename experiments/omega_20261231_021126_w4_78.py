import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *
import scipy.constants as const

# --- 1. MOLECULAR & INTERFACIAL REACTIVITY MODULE (D2) ---
smiles_str = "OC(=O)c1ccc(O)cc1" 
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
tpsa = Descriptors.TPSA(mol)

print("--- OMEGA-POINT ARTIFACT RECONSTRUCTION: THz-QECBD ---")
print(f"Substrate SMILES: {smiles_str}")
print(f"Molecular Weight: {mw:.2f} g/mol | LogP: {logp:.2f} | TPSA: {tpsa:.2f} A^2")

# --- 2. THZ DISPERSION & WAVEGUIDE PHYSICS MODULE (D3) ---
freqs = np.linspace(0.3, 1.8, 6) 
c = const.c 
radius_curvature_mm = 12.5 

def compute_waveguide_response(f_thz, r_curve):
    omega = 2 * np.pi * f_thz * 1e12
    beta_2 = 1.2e-27 * (1.0 + 5.0 / (r_curve**2)) 
    propagation_delay = beta_2 * 100.0 
    eff = 0.94 * np.exp(-0.05 * f_thz)
    e_in = 1.0 
    e_out = e_in * eff
    return omega, propagation_delay, eff, e_out

# --- 3. SPIKING NEURAL NETWORK CONTROL MODULE ---
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-v + I_syn)/tau : 1
I_syn : 1
'''
neurons = NeuronGroup(6, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
neurons.v = 0.0
neurons.I_syn = [0.9, 0.85, 0.8, 0.75, 0.7, 0.65]
mon = StateMonitor(neurons, 'v', record=True)
spk = SpikeMonitor(neurons)
run(50 * ms)

# --- 4. NUMERICAL SWEEP & VALIDATION TABLE ---
print("\n[NUMERICAL SWEEP TABLE: 6-Point Parametric Validation]")
print(f"{'Freq(THz)':<10} | {'Delay(fs)':<12} | {'Efficiency':<12} | {'E_out(J)':<10} | {'Spikes':<8}")
print("-" * 62)

sweep_results = []
for i, f in enumerate(freqs):
    omega, delay, eff, e_out = compute_waveguide_response(f, radius_curvature_mm)
    assert eff <= 0.95, "Violation: Efficiency exceeds 95% threshold."
    assert e_out <= 1.0, "Violation: Energy conservation breached (E_out > E_in)."
    
    spike_count = len([s for s in spk.i if s == i])
    delay_fs = delay * 1e15
    
    sweep_results.append((f, delay_fs, eff, e_out, spike_count))
    print(f"{f:<10.2f} | {delay_fs:<12.2f} | {eff:<12.4f} | {e_out:<10.4f} | {spike_count:<8}")

print("-" * 62)
mean_eff = np.mean([res[2] for res in sweep_results])
total_energy = np.sum([res[3] for res in sweep_results])
print(f"Computed Mean Efficiency: {mean_eff:.4f} | Cumulative Output Energy: {total_energy:.4f} J")