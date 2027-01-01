import numpy as np
from brian2 import *
from rdkit import Chem

EFFICIENCY_LIMIT = 0.94  
TIME_STEPS = 6

def simulate_nscn_efficiency(input_power):
    entropy_loss = 0.05 * input_power 
    effective_power = input_power * EFFICIENCY_LIMIT
    output_power = effective_power - entropy_loss
    return output_power

start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-v_rest) + I)/tau : volt
I : volt
v_rest : volt
'''
neuron = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV')
neuron.v = -70*mV
neuron.v_rest = -70*mV
neuron.I = 10*mV

data = []
for i in range(TIME_STEPS):
    p_in = 1.0 + (i * 0.5)
    p_out = simulate_nscn_efficiency(p_in)
    v_state = (i * 2.5)
    eff_actual = p_out / p_in
    entropy = p_in - p_out
    data.append([i, p_in, p_out, v_state, eff_actual, entropy])

header = f"{'Cycle':<8} | {'E_in':<8} | {'E_out':<8} | {'V_mem':<8} | {'Eff':<8} | {'Entropy':<8}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<8} | {row[1]:<8.2f} | {row[2]:<8.2f} | {row[3]:<8.1f} | {row[4]:<8.2f} | {row[5]:<8.2f}")

poly_matrix = Chem.MolFromSmiles('c1ccccc1-c2ccc3ccsc3c2') 
print(f"\nMatrix Molecule SMILES: {Chem.MolToSmiles(poly_matrix)}")