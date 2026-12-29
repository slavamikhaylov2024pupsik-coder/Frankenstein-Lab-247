import numpy as np
import scipy.optimize as opt
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2

mol = Chem.MolFromSmiles('C=CC(=O)OCC')
mol_weight = Descriptors.ExactMolWt(mol)

def run_simulation(input_rate):
    b2.start_scope()
    tau = 10 * b2.ms
    eqs = 'dv/dt = (input_rate - v) / tau : 1'
    group = b2.NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    monitor = b2.SpikeMonitor(group)
    b2.run(100 * b2.ms)
    return len(monitor.t)

def system_check(input_val):
    spikes = run_simulation(input_val)
    energy_in = input_val * 0.1
    energy_out = (spikes * 0.02) * 0.94 
    return energy_out, energy_in

print(f"{'Input_I':<10} | {'E_Out':<10} | {'E_In':<10} | {'Status':<10}")
print("-" * 45)

for i in np.linspace(1.0, 6.0, 6):
    e_out, e_in = system_check(i)
    status = "OPERATIONAL" if e_out <= e_in else "OVERLOAD"
    print(f"{i:<10.2f} | {e_out:<10.4f} | {e_in:<10.4f} | {status:<10}")

def objective(x):
    return (x - 0.94)**2

res = opt.minimize(objective, 0.5, bounds=[(0, 1)])

print("-" * 45)
print(f"Optimization Result: {res.fun:.6f} (Target Efficiency: 0.94)")
print(f"Molecular Weight Check: {mol_weight:.2f} Da")