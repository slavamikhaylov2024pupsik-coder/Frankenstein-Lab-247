import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import solve_ivp

# Constants: PFOA degradation energy and neuron parameters
# Energy conservation: E_out = E_in * efficiency
EFFICIENCY = 0.85
ENERGY_PER_PFOA_MOLECULE = 1.2e-19  # Joules

def neuron_model(t, y, I):
    v = y[0]
    dv_dt = (I - v) / 0.01
    return [dv_dt]

def simulate_benc_system():
    # Define PFOA molecule
    mol = Chem.MolFromSmiles('OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F')
    mol_weight = Descriptors.MolWt(mol)
    
    # Sweep inputs
    sweep_results = []
    for pfoa_density in np.linspace(10, 60, 6):
        # Calculate Input Power from electrochemical adsorption
        e_in = pfoa_density * ENERGY_PER_PFOA_MOLECULE * 1e18
        e_out = e_in * EFFICIENCY
        
        current = pfoa_density / 5.0
        sol = solve_ivp(neuron_model, [0, 0.1], [0.0], args=(current,), t_eval=np.linspace(0, 0.1, 100))
        
        # Count threshold crossings (v > 1.0)
        v_trace = sol.y[0]
        spike_count = int(np.sum((v_trace[:-1] <= 1.0) & (v_trace[1:] > 1.0)))
        
        sweep_results.append([pfoa_density, e_in, e_out, spike_count])
        
    return sweep_results

results = simulate_benc_system()

print(f"{'Density':>10} | {'E_in (nJ)':>10} | {'E_out (nJ)':>10} | {'Spikes':>10}")
print("-" * 50)
for row in results:
    print(f"{row[0]:10.2f} | {row[1]:10.4f} | {row[2]:10.4f} | {row[3]:10.0f}")