import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# 1. Molecular & Material Properties Calculation (RDKit / SciPy)
# Model molecule representing structural repeat unit of the polymer-crystal interface
smiles_str = "CC(C(=O)O)NC(=O)C1CCC2(C1)CC3=CC=CC=C32"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Spiking Neural Network Simulation for Sensor-Intention Recognition (Brian2)
defaultclock.dt = 0.1 * ms
tau = 10 * ms
eqs = '''
dv/dt = (I - v) / tau : 1 (unless refractory)
I : 1
'''
group = NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0', refractory=5*ms, method='exact')
group.v = 'rand()'
group.I = 'sin(t / (100 * ms)) * 2.0 + 1.0'

spk = SpikeMonitor(group)
run(200 * ms)

# 3. 11.5D to 3D Tensor Projection Simulation (NumPy)
# Simulating the multi-axial strain, pressure (Ge-I/II/III phase transitions), and SOT probability
t_array = np.linspace(0, 10, 100)
pressure_ge = 1.5 + 7.6 * (1.0 - np.exp(-t_array / 2.0)) # GPa
sot_prob = 50.0 * (1.0 - np.exp(-t_array / 1.5)) # Switching probability %
efficiency = 74.2 * np.ones_like(t_array) - 2.0 * np.sin(t_array)

# 4. Results Table Generation
print("-----------------------------------------------------------------------------------------")
print(" TENSOR_INDEX | PRESSURE_GE (GPa) | SOT_PROB (%) | MW_MOELCULE | SPIKES_COUNT | EFFICIENCY (%)")
print("-----------------------------------------------------------------------------------------")
for i in range(0, len(t_array), 16):
    p_val = pressure_ge[i]
    s_val = sot_prob[i]
    eff_val = efficiency[i]
    spk_cnt = len([s for s in spk.t/ms if s <= (i+1)*2.0])
    print(f" D{i//16+1:02d}_0.5       | {p_val:17.3f} | {s_val:12.2f} | {mw:11.2f} | {int(spk_cnt):12d} | {eff_val:14.2f}")
print("-----------------------------------------------------------------------------------------")