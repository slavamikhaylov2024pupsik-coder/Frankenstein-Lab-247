import numpy as np
from brian2 import *
from rdkit import Chem

# Physical constants for Halo-Neuro-Actuator
E_in_baseline = 1.0 
efficiency = 0.92

def simulate_haptic_response(pressure_sweep):
    # Brian2 SNN Simulation for Tactile Feedback
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v>0.8', reset='v=0', method='euler')
    G.I = pressure_sweep
    
    M = StateMonitor(G, 'v', record=True)
    run(50*ms)
    return M.v[0]

# Generate Sweep Table
pressures = np.linspace(0.1, 1.2, 8)
results = []

# Header for manual table formatting to avoid pandas dependency
header = f"{'Pressure':<12} | {'Neural_V':<12} | {'Energy_Out':<12} | {'State':<15}"
print(header)
print("-" * len(header))

for p in pressures:
    v_out = simulate_haptic_response(p)
    # Ensure energy conservation: E_out <= E_in and efficiency < 95%
    e_out = min(p * efficiency, E_in_baseline * 0.949)
    
    state = "Operational" if e_out < 1.0 else "Limit_Reached"
    
    print(f"{round(p, 2):<12} | {round(v_out, 3):<12} | {round(e_out, 3):<12} | {state:<15}")

# SMILES representation of the synthetic membrane component
membrane_molecule = Chem.MolFromSmiles("CCCCCCCCCCCCCCCCCC(=O)O")
print(f"\nMembrane Molecule SMILES: {Chem.MolToSmiles(membrane_molecule)}")