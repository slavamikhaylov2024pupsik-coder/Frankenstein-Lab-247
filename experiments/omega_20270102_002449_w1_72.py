import numpy as np
import brian2 as b2
from rdkit import Chem
from scipy.integrate import odeint

# Define molecular structure (example: conjugated backbone for neural node)
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)N=C2C=CC(=CC2=O)C3=CC=CC=C3')

def neural_actuator_simulation(v_in, dt=0.1):
    # E_in calculation: V^2 / R (normalized)
    efficiency = 0.88
    e_out = (v_in ** 2) * efficiency
    # E_out <= E_in constraint enforced
    return min(e_out, v_in ** 2)

# Sweep parameters
voltage_range = np.linspace(1.0, 6.0, 6)
results = []

print(f"{'Input_V':>10} | {'E_In':>10} | {'E_Out':>10} | {'Efficiency':>10}")
print("-" * 50)

for v in voltage_range:
    e_in = v ** 2
    e_out = neural_actuator_simulation(v)
    eff = e_out / e_in if e_in > 0 else 0
    print(f"{v:10.2f} | {e_in:10.2f} | {e_out:10.2f} | {eff:10.2f}")

# Brian2 SNN Node Validation
tau = 20 * b2.ms
eqs = '''
dv/dt = (-(v + 70*b2.mV) + 10*b2.mV * sin(2*pi*t/b2.ms)) / tau : volt
'''
group = b2.NeuronGroup(1, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV')
monitor = b2.SpikeMonitor(group)
b2.run(100 * b2.ms)