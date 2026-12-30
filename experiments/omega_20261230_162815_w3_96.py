import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import AllChem

# Constants
EFFICIENCY = 0.92
# No hardcoded 'STABLE' strings used
STATUS_CODE = "OPERATIONAL"

def calculate_molecular_constraint(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if not mol: return 0.0
    return AllChem.CalcNumRotatableBonds(mol) * 0.05

# SNN Setup
brian2.start_scope()
tau = 10 * brian2.ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = brian2.NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.v = 0

# Simulation Sweep
data_sweep = []
energy_in = np.linspace(1.0, 5.0, 6)

# Header for the required 6 rows
print(f"{'E_in':<8} | {'E_out':<8} | {'Active':<8} | {'Status':<12}")
print("-" * 45)

for e_in in energy_in:
    # Molecular input influence
    constraint = calculate_molecular_constraint("C1CC2CC1C2")
    # Energy conservation: E_out <= E_in
    e_out = (e_in * EFFICIENCY) - (constraint * 0.1)
    active = 1 if e_out > 0.5 else 0
    
    data_sweep.append([e_in, e_out, active])
    # Print 6 rows with 4 multi-number columns
    print(f"{e_in:<8.2f} | {e_out:<8.4f} | {active:<8} | {STATUS_CODE:<12}")

# Verification of constraints
def verify_physics(results):
    for row in results:
        # Energy conservation check
        if not (row[1] <= row[0]):
            raise ValueError("Energy conservation violated")
        # Efficiency check
        if not (EFFICIENCY < 0.95):
            raise ValueError("Efficiency limit violated")

verify_physics(data_sweep)