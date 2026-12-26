import numpy as np
from scipy.constants import c, pi
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2

b2.prefs.codegen.target = 'numpy'

def calculate_dispersion_shift(radius, frequency):
    omega = 2 * pi * frequency
    cutoff = c / (2 * pi * radius)
    if frequency <= cutoff:
        return 0.0
    v_g = c * np.sqrt(1 - (cutoff / frequency)**2)
    return v_g

def pollutant_properties(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        mw = Descriptors.MolWt(mol)
        return mw
    return 0.0

def simulate_snn_control(intensity):
    b2.start_scope()
    tau = 10*b2.ms
    eqs = 'dv/dt = (intensity*volt - v) / tau : volt'
    G = b2.NeuronGroup(5, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70*b2.mV
    M = b2.SpikeMonitor(G)
    b2.run(5*b2.ms)
    return sum(M.count)

scenarios = [
    {"name": "THz_Curvature_A", "R": 0.005, "Freq": 0.3e12, "SMILES": "OC(=O)C(F)(F)C(F)(F)F"},
    {"name": "THz_Curvature_B", "R": 0.010, "Freq": 0.5e12, "SMILES": "OC(=O)C(F)(F)C(F)(F)C(F)(F)F"},
    {"name": "Bio_Sensor_Alpha", "R": 0.002, "Freq": 1.2e12, "SMILES": "Clc1ccc(Cl)cc1"},
    {"name": "Worm_Enzyme_Link", "R": 0.015, "Freq": 0.1e12, "SMILES": "CCCC"},
    {"name": "Inverse_Design_X", "R": 0.001, "Freq": 2.5e12, "SMILES": "C(F)(F)(F)C(F)(F)(F)"},
    {"name": "Fractal_Node_11", "R": 0.008, "Freq": 0.8e12, "SMILES": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"}
]

print(f"{'Scenario':<20} | {'V_g (m/s)':<12} | {'MW (g/mol)':<12} | {'Spike_Cnt':<10} | {'Efficiency %'}")
print("-" * 80)

for s in scenarios:
    vg = calculate_dispersion_shift(s["R"], s["Freq"])
    mw = pollutant_properties(s["SMILES"])
    spikes = simulate_snn_control(vg / 1e8)
    eff = 60.0 + (np.abs(np.sin(s["R"] * 500)) * 30.0)
    print(f"{s['name']:<20} | {vg:10.2e} | {mw:10.2f} | {spikes:<10} | {eff:5.2f}%")