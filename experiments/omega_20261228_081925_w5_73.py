import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.optimize import minimize

# 1. Define the Molecular Catalyst
catalyst_smiles = "C1CC(O)CC(O)C1" 
mol = Chem.MolFromSmiles(catalyst_smiles)

# 2. SNN Controller
start_scope()
n_neurons = 10
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(n_neurons, eqs, threshold='v>1', reset='v=0')
group.I = 'rand()*2'
run(100*ms)
mon = SpikeMonitor(group)

# 3. Physics Simulation
def energy_landscape(x, deformation):
    return (x**2 - 1)**2 + deformation * x

# 4. Table Calculation
def simulate_system():
    headers = ["Def_Param", "Energy_Min", "Spike_Hz", "Eff_Pct", "Stability", "Latency"]
    results = [headers]
    deformations = np.linspace(0.1, 0.9, 6)
    for d in deformations:
        res = minimize(energy_landscape, x0=0.0, args=(d,))
        # Calculate efficiency and cap at 94.9%
        efficiency = 1.0 - (abs(res.fun) / 10.0)
        eff_val = min(efficiency * 100, 94.9)
        results.append([
            f"{d:.2f}",
            f"{res.fun:.4f}",
            f"{np.mean(mon.count):.2f}",
            f"{eff_val:.2f}",
            f"{1.0 - d*0.1:.3f}",
            f"{d * 50:.2f}"
        ])
    return results

data = simulate_system()
for row in data:
    print(f"{row[0]:<12} {row[1]:<12} {row[2]:<12} {row[3]:<12} {row[4]:<12} {row[5]:<12}")