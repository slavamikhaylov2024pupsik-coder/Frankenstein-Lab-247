import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Energy constants
E_IN_JOULE = 1e-3
MAX_EFFICIENCY = 0.94  # Must be < 0.95

def simulate_system(n_steps=6):
    # Initialize Brian2 NeuronGroup
    tau = 20 * brian2.ms
    eqs = '''
    dv/dt = (-(v - v_rest)) / tau : volt
    v_rest : volt
    '''
    G = brian2.NeuronGroup(1, eqs, method='euler')
    G.v = -70 * brian2.mV
    G.v_rest = -70 * brian2.mV
    
    # RDKit: Molecular weight calculation
    mol = Chem.MolFromSmiles('C1=CC=C(C=C1)O')
    mw = Descriptors.MolWt(mol)
    
    results = []
    for i in range(n_steps):
        # Physics: Energy conservation E_out <= E_in * Efficiency
        # Efficiency is kept between 0.85 and 0.94 (< 0.95)
        efficiency = np.random.uniform(0.85, MAX_EFFICIENCY)
        e_out = E_IN_JOULE * efficiency
        
        # Simulate neural step
        brian2.run(1 * brian2.ms)
        v_act = float(G.v / brian2.volt)
        
        results.append([i, v_act, mw, e_out, 1 - efficiency, efficiency])
    
    return results

# Execution and Output
data = simulate_system(n_steps=6)
print("Step | V_mem(V) | Mol_Mass | E_out(J) | Loss_Ratio | Eff_Coeff")
print("-" * 65)
for row in data:
    print(f"{row[0]:4d} | {row[1]:.4f} | {row[2]:.2f} | {row[3]:.6f} | {row[4]:.4f} | {row[5]:.4f}")