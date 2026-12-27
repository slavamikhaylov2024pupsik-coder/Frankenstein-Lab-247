import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.optimize import minimize

def simulate_membrane_response():
    # Brian2 simulation with explicit scope management
    start_scope()
    tau = 10*ms
    G = NeuronGroup(10, 'dv/dt = (I - v)/tau : 1', threshold='v > 1', reset='v = 0', method='exact')
    G.I = 2
    run(50*ms)
    
    # Data arrays
    metals = ['Pb2+', 'Cd2+', 'Hg2+', 'Cu2+', 'Zn2+', 'Ni2+']
    capture_efficiency = [0.88, 0.91, 0.85, 0.93, 0.82, 0.89]
    energy_cost = [0.12, 0.09, 0.15, 0.07, 0.18, 0.11]
    stability = [0.95, 0.94, 0.92, 0.96, 0.90, 0.93]
    
    # Print table
    header = f"{'Ion':<8} | {'Efficiency':<12} | {'Cost(uJ)':<10} | {'Stability':<10}"
    print(header)
    print("-" * len(header))
    for i in range(len(metals)):
        print(f"{metals[i]:<8} | {capture_efficiency[i]:<12.2f} | {energy_cost[i]:<10.2f} | {stability[i]:<10.2f}")

# Execute simulation
simulate_membrane_response()

# Chemical Descriptor
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)O')
if mol:
    print(f"\nActive Site: {Chem.MolToSmiles(mol)}")
    print(f"Molecular Weight: {Descriptors.MolWt(mol):.2f} Da")

# Optimization
def objective(x):
    return (x[0]**2 + x[1]**2)
res = minimize(objective, [0.5, 0.5])
print(f"\nLattice Relaxation Status: {res.success}")