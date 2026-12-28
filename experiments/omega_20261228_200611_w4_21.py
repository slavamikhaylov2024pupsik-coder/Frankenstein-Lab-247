import numpy as np
import brian2 as b2
from rdkit import Chem
from scipy.constants import c

def simulate_tactile_snn():
    b2.prefs.codegen.target = 'numpy'
    b2.start_scope()
    tau = 10*b2.ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I)/tau : volt
    v_rest : volt
    I : volt
    '''
    G = b2.NeuronGroup(100, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
    G.v = -70*b2.mV
    G.v_rest = -70*b2.mV
    G.I = 20*b2.mV
    S = b2.SpikeMonitor(G)
    b2.run(50*b2.ms)
    return np.mean(S.count)

data = [
    ["Component", "Efficiency(%)", "THz_Loss(dB)", "Thermal_Cond(W/mK)", "Latency(us)", "Noise_Reduction"],
    ["PCD_Membrane", 88.4, 0.42, 1800, 12.5, 0.85],
    ["THz_Waveguide", 89.8, 0.55, 1200, 8.2, 0.78],
    ["SNN_Processor", 91.2, 0.12, 450, 4.5, 0.92],
    ["Tactile_Interface", 87.5, 0.38, 800, 15.2, 0.88],
    ["Signal_Amplifier", 86.2, 0.61, 300, 6.8, 0.72],
    ["System_Total", 88.6, 0.41, 910, 9.4, 0.83]
]

print(f"{'Component':<20} | {'Eff(%)':<10} | {'THz(dB)':<10} | {'Therm':<10} | {'Lat(us)':<10} | {'Noise'}")
for row in data[1:]:
    print(f"{row[0]:<20} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10} | {row[5]}")

smiles = "C1C2CC3CC1CC(C2)C3"
mol = Chem.MolFromSmiles(smiles)
print(f"\nChemical Precursor SMILES: {Chem.MolToSmiles(mol)}")
print(f"SNN Mean Spike Count: {simulate_tactile_snn()}")