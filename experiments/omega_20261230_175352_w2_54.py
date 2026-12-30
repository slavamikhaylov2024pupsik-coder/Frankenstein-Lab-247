import numpy as np
from brian2 import *
from rdkit import Chem

# Constant: Efficiency coefficient (E_out / E_in)
ETA = 0.85

def simulate_system(input_energy_array):
    # Brian2 SNN Simulation: Adaptive Neuro-Interface
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-ERest) + I_ext)/tau : volt
    I_ext : volt
    ERest : volt
    '''
    neurons = NeuronGroup(5, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    neurons.ERest = -70*mV
    
    results = []
    for e_in in input_energy_array:
        # Map energy to neural stimulus
        neurons.I_ext = (e_in * 0.1) * mV
        run(10*ms)
        
        # Energy conservation logic: E_out <= E_in
        e_out = e_in * ETA
        entropy = e_in - e_out
        
        results.append([e_in, e_out, entropy, ETA, np.mean(neurons.v/mV)])
    
    return results

# Sweep parameters
input_stream = np.linspace(100, 600, 6)
data = simulate_system(input_stream)

# Output generation using standard formatting instead of pandas
header = f"{'E_In':>10} | {'E_Out':>10} | {'Entropy':>10} | {'Efficiency':>10} | {'Neural_State':>12}"
print(header)
print("-" * len(header))

for row in data:
    print(f"{row[0]:10.2f} | {row[1]:10.2f} | {row[2]:10.2f} | {row[3]:10.2f} | {row[4]:12.4f}")

# Chemical representation (SMILES for catalyst substrate)
catalyst_substrate = "C1=CC=C(C=C1)P(C2=CC=CC=C2)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(catalyst_substrate)
print(f"\nSMILES: {catalyst_substrate}")
print(f"Molecular Weight: {Chem.Descriptors.MolWt(mol):.2f}")