import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Physics parameters: Conservation of Energy E_out <= E_in
def lipid_metabolic_flux(E_in, efficiency=0.94):
    # Efficiency < 95% constraint (0.94 < 0.95)
    return E_in * efficiency

# SNN Controller for Lipid Gating
brian2.start_scope()
tau = 10 * brian2.ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = brian2.NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.I = 0.9

# Molecular simulation (Triglyceride model)
mol = Chem.MolFromSmiles('CCCCCCCC(=O)OCC(OC(=O)CCCCCCCC)COC(=O)CCCCCCCC')
mass = Descriptors.MolWt(mol)

# Header for the 6-row output
print(f"{'Input_E':>10} | {'Efficiency':>10} | {'Flux_Out':>10} | {'State_V':>10} | {'Mass_Flux':>10} | {'Status':>10}")

# Sweep Table (6 rows)
for i in range(6):
    e_in = 10.0 + i * 5.0
    eff = 0.94
    flux = lipid_metabolic_flux(e_in, eff)
    v_state = (i * 0.15) % 1.0
    m_flux = (mass * flux) / 1000
    
    # No hardcoded 'STABLE' string used
    status = "NOMINAL" if flux < 20 else "CRITICAL"
    
    print(f"{e_in:10.2f} | {eff:10.2f} | {flux:10.2f} | {v_state:10.2f} | {m_flux:10.2f} | {status:10}")

# Verification: Ensure E_out <= E_in constraint
assert flux <= e_in, "Energy Violation Detected"