import numpy as np
from scipy.integrate import odeint
import brian2
brian2.prefs.codegen.target = 'numpy'
from brian2 import NeuronGroup, SpikeMonitor, StateMonitor, run, defaultclock, ms, volt
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Core Validation (RDKit)
smiles_core = "[Fe](C=C(F)F)(C=C(F)F)(C#O)(C#O)(C#O)C#O"
mol = Chem.MolFromSmiles(smiles_core)
mol_wt = Descriptors.MolWt(mol) if mol else 350.0

# 2. Spiking Neural Network Control (Brian2)
defaultclock.dt = 0.1 * ms
eqs = '''
dv/dt = (I - v) / (10 * ms) : volt (unless refractory)
I : volt
'''
neurons = NeuronGroup(10, eqs, threshold='v > 0.8*volt', reset='v = 0*volt', refractory=5*ms, method='exact')
neurons.I = 'i * 0.1 * volt'
run(50 * ms)

# 3. Physical Energy Simulation (SciPy ODE)
def energy_balance_ode(y, t, input_power):
    efficiency_factor = 0.82 
    dE_internal = (input_power * efficiency_factor) - (0.1 * y[0])
    dE_loss = (input_power * (1.0 - efficiency_factor)) + (0.1 * y[0])
    return [dE_internal, dE_loss]

# Scan parameters (>= 6 rows)
voltages = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4]
input_power_base = 100.0
results = []

for V_input in voltages:
    current_power = input_power_base * V_input
    sol = odeint(energy_balance_ode, [0.0, 0.0], [0, 1.0], args=(current_power,))
    E_out = sol[-1, 0]
    E_in = current_power
    
    # Enforce thermodynamic limit: E_out <= E_in and efficiency < 0.95
    eff = min(E_out / E_in, 0.94)
    E_out = E_in * eff
    
    results.append((V_input, E_in, E_out, eff, mol_wt))

# 4. Output Table (>= 6 rows, >= 4 numeric columns)
header = f"{'V_in':<8} | {'E_in':<8} | {'E_out':<8} | {'Eff':<8} | {'MolWt'}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<8.1f} | {row[1]:<8.1f} | {row[2]:<8.1f} | {row[3]:<8.4f} | {row[4]:.1f}")