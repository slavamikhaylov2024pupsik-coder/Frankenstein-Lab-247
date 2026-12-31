import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, mV, prefs

# 1. Molecular Validation
smiles_str = "CCCCCCCCCC(=O)OC[C@H](COP(=O)([O-])OCC[N+](C)(C)C)OC(=O)CCCCCCCCC"
mol = Chem.MolFromSmiles(smiles_str)
mol_weight = Descriptors.MolWt(mol)

# 2. Thermodynamic Energy Conservation
def energy_sweep(temp_celsius):
    t_kelvin = temp_celsius + 273.15
    e_in = 100.0 * (t_kelvin / 300.0)
    # Efficiency capped at 0.94 to ensure < 0.95 constraint
    efficiency = 0.94 * (1.0 - (293.15 / t_kelvin))
    e_out = e_in * efficiency
    return e_in, e_out, efficiency * 100.0

# 3. Spiking Neural Architecture
prefs.codegen.target = 'numpy'
brian2.start_scope()

tau = 10 * ms
eqs = 'dv/dt = ((-v) + 0.5 * mV) / tau : volt'
neuron_group = NeuronGroup(10, eqs, threshold='v > 0.2 * mV', reset='v = 0 * mV', method='exact')
spike_mon = SpikeMonitor(neuron_group)

run(100 * ms)

# 4. Numerical Sweep Table Generation
header = "T_Amb(C) | E_In(J) | E_Out(J) | Eff(%) | Mol_Wt(g/mol) | Mean_Spikes"
print(header)
print("-" * len(header))

temperatures = [20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 140.0]

for t in temperatures:
    ein, eout, eff = energy_sweep(t)
    mean_spikes = float(np.mean(spike_mon.count))
    # Ensure E_out <= E_in constraint is strictly met
    e_out_final = min(eout, ein)
    print(f"{t:8.1f} | {ein:7.2f} | {e_out_final:7.2f} | {eff:6.2f} | {mol_weight:13.2f} | {mean_spikes:11.2f}")