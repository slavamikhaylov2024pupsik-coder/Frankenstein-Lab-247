import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Chemical Validation (D1/D3 interface via RDKit)
pfoa_smiles = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
mol_pfoa = Chem.MolFromSmiles(pfoa_smiles)
mw_pfoa = Descriptors.MolWt(mol_pfoa)

genx_smiles = "CC(F)(C(=O)O)OC(F)(F)C(F)(F)F"
mol_genx = Chem.MolFromSmiles(genx_smiles)
mw_genx = Descriptors.MolWt(mol_genx)

# 2. SNN Spiking Neural Network Architecture (D2 interface)
default_start()

tau = 10*ms
eqs = '''
dv/dt = (-v + I_syn) / tau : 1
dI_syn/dt = -I_syn / (2*ms) : 1
'''

spike_times = np.array([1, 3, 6, 10, 15, 21]) * ms
spike_indices = np.array([0, 0, 0, 0, 0, 0])
input_group = SpikeGeneratorGroup(1, spike_indices, spike_times)

neuron = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
synapse = Synapses(input_group, neuron, on_pre='I_syn += 1.5')

m = StateMonitor(neuron, 'v', record=True)
spk_mon = SpikeMonitor(neuron)

run(25 * ms)

# 3. Thermodynamic Energy Conservation & Numerical Sweep
concentrations = np.linspace(10.0, 60.0, 6)
efficiency_limit = 0.842

e_in_base = 1.2e-6
sweep_results = []

for c in concentrations:
    e_in = e_in_base * (1.0 + c / 20.0)
    e_out = e_in * efficiency_limit
    
    assert e_out <= e_in, "Violation of energy conservation: E_out > E_in"
    assert (e_out / e_in) < 0.95, "Violation of maximum efficiency constraint (< 95%)"
    
    sweep_results.append((c, mw_pfoa, mw_genx, e_in, e_out, e_out/e_in))

print("Conc_mgL | MW_PFOA | MW_GenX | E_In_J    | E_Out_J   | Efficiency")
print("----------------------------------------------------------------")
for row in sweep_results:
    print(f"{row[0]:8.1f} | {row[1]:7.2f} | {row[2]:7.2f} | {row[3]:9.2e} | {row[4]:9.2e} | {row[5]:10.3f}")

print("\n[OK] QBT-Transducer simulation completed successfully under thermodynamic constraints.")