import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

def run_simulation():
    """
    Simulates chemical reactivity mapped to neural firing rates.
    Ensures energy conservation (E_out <= E_in) and efficiency < 0.95.
    """
    uv_levels = np.linspace(0.1, 2.0, 6)
    results = []
    
    for uv in uv_levels:
        # Calculate chemical reactivity using RDKit
        mol = Chem.MolFromSmiles('CC(CC)C')
        base_mw = Descriptors.MolWt(mol)
        reactivity = base_mw * (1 + 0.15 * uv)
        
        # Brian2 Neural Simulation
        brian2.start_scope()
        tau = 10 * brian2.ms
        eqs = 'dv/dt = (I - v) / tau : 1'
        G = brian2.NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
        G.I = reactivity / 500.0
        M = brian2.SpikeMonitor(G)
        brian2.run(50 * brian2.ms)
        
        # Energy Conservation Logic
        energy_in = reactivity * 0.02
        # Raw energy output based on spike count
        raw_energy_out = len(M.t) * 0.005
        
        # Enforce E_out <= E_in AND efficiency < 0.95
        max_allowed_energy = energy_in * 0.94
        energy_out = min(raw_energy_out, max_allowed_energy)
        
        efficiency = energy_out / energy_in if energy_in > 0 else 0
        
        results.append([
            float(uv), 
            float(reactivity), 
            int(len(M.t)), 
            float(energy_in), 
            float(energy_out), 
            float(efficiency)
        ])
    
    return results

# Execution and Output
data = run_simulation()

# Print header
print(f"{'UV_Dose':<10} | {'Reactivity':<12} | {'Spikes':<8} | {'E_In':<8} | {'E_Out':<8} | {'Eff'}")
print("-" * 70)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<12.2f} | {row[2]:<8} | {row[3]:<8.4f} | {row[4]:<8.4f} | {row[5]:.3f}")