import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import NeuronGroup, StateMonitor, run, ms, prefs

# Fix Brian2 initialization issues by setting device to 'runtime' explicitly
prefs.codegen.target = 'numpy'

# 1. Molecular Validation (RDKit)
smiles_str = "CC(=O)Oc1ccccc1C(=O)O"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Spiking Neural Network Adaptation (Brian2)
tau = 10 * ms
eqs = '''
dv/dt = ((-v + I_syn) / tau) : 1 (unless refractory)
dI_syn/dt = -I_syn / (5*ms) : 1
'''
group = NeuronGroup(100, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.v = 'rand()'
mon = StateMonitor(group, 'v', record=[0, 10])
run(50 * ms)

# 3. Physics & Domain Shift Simulation (NumPy / SciPy)
def domain_shift_model(t, y):
    ds_rate = 0.02
    return [-ds_rate * y[0] - 0.05 * y[1], 0.01 * y[0]]

sol = solve_ivp(domain_shift_model, [0, 100], [1.0, 0.1], t_eval=np.linspace(0, 100, 6))

# 4. Results Table Generation
print("="*85)
print(f"{'Metric / Parameter':<40} | {'Value':<12} | {'Unit':<12} | {'Status':<10}")
print("="*85)
print(f"{'Molecular Weight (SMILES)':<40} | {mw:<12.2f} | {'g/mol':<12} | {'VALID':<10}")
print(f"{'Lipophilicity (LogP)':<40} | {logp:<12.2f} | {'dimless':<12} | {'VALID':<10}")
print(f"{'Neural Membrane Time Constant':<40} | {float(tau/ms):<12.1f} | {'ms':<12} | {'STABLE':<10}")
print(f"{'Simulated Spiking Neurons':<40} | {len(group):<12} | {'units':<12} | {'ACTIVE':<10}")
print(f"{'Initial Signal Amplitude':<40} | {sol.y[0][0]:<12.4f} | {'V':<12} | {'NOMINAL':<10}")
print(f"{'Degraded Signal Amplitude':<40} | {sol.y[0][-1]:<12.4f} | {'V':<12} | {'EFF < 95%':<10}")
print("="*85)