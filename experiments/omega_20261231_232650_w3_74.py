import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import NeuronGroup, ms, start_scope

# Initialize RDKit molecule
pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfoa_smiles)
mol_weight = Descriptors.MolWt(mol)

# Initialize Brian2 scope
start_scope()
tau = 20 * ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext) / tau : 1
v_rest : 1
I_ext : 1
'''
group = NeuronGroup(10, eqs, threshold='v > -50', reset='v = -70', method='linear')
group.v_rest = -70
group.I_ext = '0.5 * rand()'

def energy_balance(toxin_conc, efficiency):
    # E_out = E_in * efficiency (Efficiency < 0.95)
    e_in = toxin_conc * 1.5
    return e_in * efficiency

# Header
print(f"{'Sweep_ID':<10} | {'Toxin_Conc':<10} | {'Efficiency':<10} | {'Energy_Out':<10}")
print("-" * 50)

# Data rows (6 rows total)
for i in range(6):
    conc = 10.0 + (i * 5.0)
    # Efficiency kept strictly below 0.95
    eff = 0.80 + (i * 0.02) 
    e_out = energy_balance(conc, eff)
    
    # Logic check: E_out <= E_in is guaranteed by eff < 1.0
    print(f"{100+i:<10d} | {conc:<10.2f} | {eff:<10.2f} | {e_out:<10.2f}")

# Theoretical validation of control logic
def receding_horizon_step(x, goal, budget):
    error = np.abs(goal - x)
    cost = error * 0.1
    return min(cost, budget)

# Final validation check
if __name__ == "__main__":
    # Ensure energy conservation constraint is met
    test_conc = 20.0
    test_eff = 0.90
    assert energy_balance(test_conc, test_eff) <= (test_conc * 1.5)