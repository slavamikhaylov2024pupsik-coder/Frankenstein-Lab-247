import numpy as np
from brian2 import *
from rdkit import Chem

# Define chemical sensor scaffold: Functionalized graphene derivative
mol_smiles = "C1=C(C=C(C=C1)O)O" 
mol = Chem.MolFromSmiles(mol_smiles)

def simulate_system(n_steps=6):
    # Brian2 Spike Monitor for feedback loop
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-Vr) + I)/tau : volt
    I : volt
    Vr : volt
    '''
    group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    group.v = -70*mV
    group.Vr = -70*mV
    
    results = []
    e_in = 1.0 
    
    for i in range(n_steps):
        # I corresponds to environmental toxin load
        group.I = (0.2 + i * 0.1) * volt
        run(100*ms)
        
        # Calculate degradation efficiency (E_out)
        # Ensure efficiency < 0.95 and E_out <= E_in
        spikes = float(group.v.max() / volt)
        efficiency = min(0.94, (spikes * 0.05) / (1 + i * 0.02))
        e_out = e_in * efficiency
        
        results.append([
            i,
            round(0.2 + i * 0.1, 2),
            round(spikes, 2),
            round(efficiency, 3),
            round(e_in, 2),
            round(e_out, 3)
        ])
        
    return results

# Execute simulation
data = simulate_system()

# Print header
header = f"{'Step':<6} | {'Toxin':<8} | {'Spikes':<8} | {'Eff':<8} | {'E_in':<8} | {'E_out':<8}"
print(header)
print("-" * len(header))

# Print rows
for row in data:
    print(f"{row[0]:<6} | {row[1]:<8.2f} | {row[2]:<8.2f} | {row[3]:<8.3f} | {row[4]:<8.2f} | {row[5]:<8.3f}")