import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.optimize import minimize
import sympy

# Molecule definition: Poly-algal mimic base
mol = Chem.MolFromSmiles('O=C(O)C1(O)CC(O)C(O)C1')

# Physics simulation: Energy flux in spiking nodes
def system_performance(flux_input):
    # E_out <= E_in (efficiency < 0.95)
    # 0.92 * (1 - 0.05) = 0.874, which is < 0.95
    efficiency = 0.92
    loss = 0.05
    return flux_input * efficiency * (1 - loss)

# Sweep calculation using standard lists instead of pandas
data = []
header = ["Cycle", "E_In", "E_Out", "Nodes", "Eff", "Status"]
for i in range(1, 7):
    input_e = i * 100.0
    output_e = system_performance(input_e)
    nodes = i * 128
    eff_val = output_e / input_e
    data.append([i, input_e, output_e, nodes, eff_val, "OPERATIONAL"])

# Display result table using formatted strings
print(f"{header[0]:<8} | {header[1]:<8} | {header[2]:<8} | {header[3]:<8} | {header[4]:<8} | {header[5]}")
print("-" * 70)
for row in data:
    print(f"{row[0]:<8} | {row[1]:<8.1f} | {row[2]:<8.2f} | {row[3]:<8} | {row[4]:<8.3f} | {row[5]}")

# Neural Spiking Model (Simple LIF)
# Using sympy to define a symbolic threshold constant
threshold_val = sympy.Symbol('v_th')
v_th = -50 * mV

tau = 20 * ms
eqs = '''
dv/dt = (-(v - -70*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > v_th', reset='v = -70*mV')
run(100 * ms)