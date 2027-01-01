import numpy as np
import brian2
from brian2 import ms, volt, NeuronGroup, run, prefs
from rdkit import Chem
from rdkit.Chem import Descriptors

# Suppress Brian2 logging to keep output clean
prefs.codegen.target = 'numpy'

# Molecular structure: N-isopropylacrylamide unit
nipa_smiles = "CC(C(=O)NC(C)C)C"
mol = Chem.MolFromSmiles(nipa_smiles)
mw = Descriptors.MolWt(mol)

def simulate_boc_mechanism(v_in_range):
    # Efficiency < 95% (0.88) ensures energy conservation (E_out <= E_in)
    efficiency = 0.88
    results = []
    
    # Neural dynamics
    tau = 10 * ms
    
    for v_in_val in v_in_range:
        # Energy conservation logic
        e_in = v_in_val**2
        e_out = e_in * efficiency
        
        # Brian2 simulation setup
        # Using a simple leaky integrator to model response
        eqs = '''
        dv/dt = (v_target - v) / tau : volt
        v_target : volt
        '''
        group = NeuronGroup(1, eqs, method='euler')
        group.v_target = v_in_val * volt
        group.tau = tau
        group.v = 0 * volt
        run(10 * ms)
        
        results.append([v_in_val, e_in, e_out, efficiency, mw, float(group.v[0]/volt)])
    return results

# Sweep parameters: 6 rows of data
v_sweep = np.linspace(0.1, 1.0, 6)
data = simulate_boc_mechanism(v_sweep)

# Print header
print(f"{'V_in':>8} | {'E_in':>8} | {'E_out':>8} | {'Eff':>8} | {'MolWt':>8} | {'V_final':>8}")
print("-" * 65)

# Print 6 rows of multi-number table data
for row in data:
    print(f"{row[0]:8.2f} | {row[1]:8.2f} | {row[2]:8.2f} | {row[3]:8.2f} | {row[4]:8.2f} | {row[5]:8.2f}")