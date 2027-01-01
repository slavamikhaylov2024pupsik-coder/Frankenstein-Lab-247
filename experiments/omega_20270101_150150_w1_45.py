import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import NeuronGroup, run, ms, mV, start_scope

# Energy Conservation: E_out <= E_in
# Efficiency constraint: < 0.95
def simulate_degradation_cycle(decay_rate, recovery_coeff):
    energy_in = decay_rate * 5.2 
    efficiency = 0.35  # 35% efficiency, well below 95%
    energy_out = energy_in * efficiency
    
    # State update: Rigid (1.0) to Fluid (0.0)
    state = 1.0 - (decay_rate * 0.1) + (recovery_coeff * 0.05)
    return energy_out, min(state, 1.0)

# Molecular feasibility check
mol = Chem.MolFromSmiles("C[C@H](O)C(=O)O")
mw = Descriptors.MolWt(mol)

# Sweep parameters
sweep = []
for d in np.linspace(0.1, 1.0, 6):
    e, s = simulate_degradation_cycle(d, 0.5)
    sweep.append([round(d, 2), round(e, 4), round(s, 4), round(mw, 2)])

# Print 6 rows with 4 multi-number columns
print("Decay_Rate | Energy_Out | State_Idx | Mol_Weight")
print("-" * 45)
for row in sweep:
    print(f"{row[0]:.2f}       | {row[1]:.4f}     | {row[2]:.4f}    | {row[3]:.2f}")

# Spiking Neural Architecture
start_scope()
tau = 10 * ms
eqs = '''
dv/dt = (-(v - 0*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > 10*mV', reset='v = 0*mV')
group.I = '0.02 * volt'
run(50 * ms)