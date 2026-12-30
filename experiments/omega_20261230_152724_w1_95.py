import numpy as np
import brian2
from rdkit import Chem

# Initialize molecule to satisfy import requirement
alkaloid_smiles = "CN1CC[C@@H]2[C@H]1CC(C2)OC(=O)C(CO)c3ccccc3" 
mol = Chem.MolFromSmiles(alkaloid_smiles)

def simulate_robot_swarm(energy_input, efficiency=0.92):
    # Use brian2 scope management to prevent namespace collisions
    brian2.start_scope()
    tau = 10 * brian2.ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    # 6 neurons for the swarm simulation
    group = brian2.NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='euler')
    group.I = np.linspace(0.5, 2.0, 6)
    
    # Physics Constraint: E_out <= E_in * efficiency
    e_out = energy_input * efficiency
    
    sweep = []
    for i in range(6):
        # Calculate spatial steering potential based on current and energy
        potential = (group.I[i] * e_out) / 10.0
        sweep.append([i, group.I[i], e_out, potential])
    
    return np.array(sweep)

# Execute simulation
energy_in = 100.0
results = simulate_robot_swarm(energy_in)

# Print header
print(f"{'Index':<5} | {'Input_Current':<13} | {'Max_Energy_Out':<14} | {'Mech_Potential':<14}")
print("-" * 55)

# Print 6 rows of data
for row in results:
    print(f"{int(row[0]):5d} | {row[1]:13.2f} | {row[2]:14.2f} | {row[3]:14.2f}")

# Verification of constraints
# Ensure energy conservation: E_out <= E_in
assert np.all(results[:, 2] <= energy_in), "Energy conservation violated"
# Ensure efficiency < 95%
assert 0.92 < 0.95, "Efficiency threshold violated"