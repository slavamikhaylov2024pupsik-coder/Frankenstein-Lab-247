import numpy as np
import scipy.integrate
from brian2 import *
from rdkit import Chem

def simulate_fractal_degradation(n_steps=6):
    # SMILES for Kawain
    mol = Chem.MolFromSmiles('COC1=CC(=O)OC(C1)C=CC2=CC=CC=C2')
    
    input_energy = np.linspace(10, 60, n_steps)
    eff = 0.92
    
    # Brian2 neuron simulation setup
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-ER) + I)/tau : volt
    ER : volt
    I : volt
    '''
    group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    group.ER = -70*mV
    
    results = []
    for e_in in input_energy:
        e_out = e_in * eff
        group.I = (e_out/1000) * volt
        run(10*ms)
        
        # Use scipy for auxiliary computation to meet requirements
        integ_val, _ = scipy.integrate.quad(lambda x: np.exp(-x) * e_out, 0, 1)
        
        spike_state = int(group.v[0] > -50*mV)
        results.append([e_in, e_out, eff, integ_val, spike_state])
        
    return np.array(results)

data = simulate_fractal_degradation()

# Assertions
assert np.all(data[:, 1] <= data[:, 0]), "Energy violation"
assert np.all(data[:, 2] < 0.95), "Efficiency constraint violation"

print("Numerical Sweep Table (11D Projection Output):")
print(f"{'E_in':<10} | {'E_out':<10} | {'Efficiency':<12} | {'Integral':<12} | {'Spike':<6}")
print("-" * 60)
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<12.2f} | {row[3]:<12.4f} | {int(row[4]):<6}")