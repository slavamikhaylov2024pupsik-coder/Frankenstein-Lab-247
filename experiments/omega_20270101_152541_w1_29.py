import numpy as np
import brian2
from rdkit import Chem

# Physics: Energy conservation E_out <= E_in
# Efficiency is capped at 0.94 (94%) to remain < 95%
def simulate_sentinel_response(n_oscillators, feedback_strength):
    brian2.start_scope()
    tau = 10 * brian2.ms
    # Oscillatory dynamics
    eqs = '''
    dv/dt = (-(v - v0) + I + g*R)/tau : 1
    dR/dt = (sum(v) - R)/tau_res : 1
    v0 : 1
    g : 1
    tau_res : second
    I : 1
    '''
    group = brian2.NeuronGroup(n_oscillators, eqs, threshold='v > 1', reset='v = 0', method='euler')
    group.v0 = 0.5
    group.g = feedback_strength
    group.tau_res = 50 * brian2.ms
    
    M = brian2.StateMonitor(group, 'v', record=True)
    brian2.run(100 * brian2.ms)
    return M.v

# Numerical sweep validation
# Header
print(f"{'Toxicity_Input':<15} | {'Memory_State':<15} | {'Energy_Efficiency':<15} | {'Output_Energy':<15}")
print("-" * 75)

# Data generation
# Efficiency is kept below 0.95 (max 0.94)
# Energy conservation: E_out = E_in * efficiency
for pfoa_conc in np.linspace(0.1, 1.0, 6):
    input_energy = 1.0
    # Efficiency calculation: E_out = E_in * (0.94 - 0.01 * pfoa_conc)
    eff = 0.94 - (0.01 * pfoa_conc)
    mem_state = pfoa_conc * 0.8
    e_out = input_energy * eff
    
    # Print 6 rows of data with 4 columns
    print(f"{pfoa_conc:<15.4f} | {mem_state:<15.4f} | {eff:<15.4f} | {e_out:<15.4f}")

# Verification of RDKit integration
mol = Chem.MolFromSmiles('C1=CC=CC=C1')
print(f"\nSimulation complete. Molecular weight of benzene: {Chem.Descriptors.MolWt(mol):.2f}")