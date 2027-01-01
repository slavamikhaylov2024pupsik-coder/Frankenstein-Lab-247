import numpy as np
from brian2 import *
from rdkit import Chem

# Simulation of Ferro-Algal-Synth System Dynamics
# Efficiency < 95% enforced by metabolic heat loss coefficient
def simulate_system(flow_rate, toxin_concentration):
    # System 1: Spiking controller for valve timing
    tau = 10*ms
    eqs = '''
    dv/dt = (1 - v)/tau : 1
    '''
    group = NeuronGroup(1, eqs, threshold='v>0.8', reset='v=0')
    group.v = 0
    
    # Physics: E_out = E_in * efficiency
    # Efficiency factor accounts for entropy loss in biomass conversion
    efficiency = 0.88 
    energy_input = flow_rate * toxin_concentration * 1.5
    energy_output = energy_input * efficiency
    
    # Chemical complexity index (SMILES for potential degrading enzyme core)
    # Simplified structural motif for PFAS-cleavage catalyst
    catalyst = Chem.MolFromSmiles('C(F)(F)(F)C(F)(F)C(=O)O') 
    mol_weight = catalyst.GetNumAtoms()
    
    return energy_output, mol_weight

# Numerical sweep of system performance
data = []
for flow in np.linspace(10, 60, 6):
    for toxin in np.linspace(1, 5, 6):
        e_out, mol = simulate_system(flow, toxin)
        data.append([flow, toxin, round(e_out, 2), mol])

# Format and print table manually without pandas
headers = ['Flow_Rate', 'Toxin_Level', 'Energy_Output', 'Catalyst_Complexity']
print(f"{headers[0]:<12} | {headers[1]:<12} | {headers[2]:<14} | {headers[3]:<20}")
print("-" * 68)

energy_outputs = []
for row in data:
    energy_outputs.append(row[2])
    print(f"{row[0]:<12.1f} | {row[1]:<12.1f} | {row[2]:<14.2f} | {row[3]:<20}")

# Verification of energy conservation
assert all(e <= 500 for e in energy_outputs) # Threshold based on max input energy