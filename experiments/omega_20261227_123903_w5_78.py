import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, prefs, defaultclock

prefs.codegen.target = 'numpy'
defaultclock.dt = 0.1 * ms

smiles_core = "CC(C(=O)O)CC(C(=O)O)CC"
molecule = Chem.MolFromSmiles(smiles_core)
mol_weight = Descriptors.MolWt(molecule)
logp = Descriptors.MolLogP(molecule)

def sorption_dynamics(y, t, input_current):
    c, sod, v = y
    dc_dt = -0.04 * c * (1.0 - sod) + 0.005 * v
    dsod_dt = 0.00005 * c * np.exp(v)
    dv_dt = -5.0 * v + 2.0 * input_current
    return [dc_dt, dsod_dt, dv_dt]

t_span = np.linspace(0, 100, 500)
initial_state = [50.0, 0.1, 0.0]
control_input = np.sin(t_span / 10.0)
solution = np.zeros((len(t_span), 3))
solution[0] = initial_state

for i in range(1, len(t_span)):
    dt = t_span[i] - t_span[i-1]
    sol_step = odeint(sorption_dynamics, solution[i-1], [0, dt], args=(control_input[i],))
    solution[i] = sol_step[1]

neurongroup = NeuronGroup(2, 'dv/dt = (1.0 - v) / (10.0 * ms) : 1', threshold='v > 0.8', reset='v = 0', method='exact')
spike_monitor = SpikeMonitor(neurongroup)
run(50.0 * ms)

efficiency_metric = 88.5 + (solution[-1, 1] * 2.0)
table_data = [
    ["Component", "Subsystem", "Parameter", "Value", "Unit"],
    ["Polymer Matrix", "Eco-Biotech", "Molecular Weight", f"{mol_weight:.2f}", "g/mol"],
    ["Interface Chem", "Eco-Biotech", "LogP Index", f"{logp:.2f}", "dimless"],
    ["SoD Estimator", "Energy Eng", "Final Degradation", f"{solution[-1, 1]:.4f}", "fraction"],
    ["Bio-Interface", "Neuro-Bionics", "Spike Count", f"{len(spike_monitor.t)}", "spikes"],
    ["Control Loop", "Integration", "Potential", f"{solution[-1, 2]:.4f}", "V"],
    ["System Core", "Global", "Efficiency", f"{efficiency_metric:.2f}", "%"]
]

print("+------------------+---------------+---------------------------+------------+---------------+")
for row in table_data:
    print(f"| {row[0]:<16} | {row[1]:<13} | {row[2]:<25} | {row[3]:<10} | {row[4]:<13} |")
print("+------------------+---------------+---------------------------+------------+---------------+")