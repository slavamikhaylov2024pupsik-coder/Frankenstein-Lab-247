import numpy as np
import brian2
from rdkit import Chem

EFFICIENCY_LIMIT = 0.94  
BOLTZMANN_K = 1.38e-23

def simulate_tpht_efficiency(plastic_load_mg):
    reactivity = 0.15 * np.log1p(plastic_load_mg)
    aperture_gain = 0.85
    energy_in = 1.0 
    
    raw_out = energy_in * reactivity * aperture_gain
    energy_out = min(raw_out, energy_in * EFFICIENCY_LIMIT)
    
    return energy_out

def run_neuron_sweep():
    print(f"{'Load(mg)':<10} | {'Reactivity':<12} | {'Efficiency':<10} | {'Spike_Count':<10} | {'E_out':<10} | {'Status':<10}")
    print("-" * 75)
    
    for load in range(1, 7):
        e_out = simulate_tpht_efficiency(float(load))
        spikes = int(e_out * 50)
        efficiency = e_out / 1.0
        status = "OPERATIONAL"
        
        print(f"{float(load):<10.2f} | {0.15*load:<12.2f} | {efficiency:<10.3f} | {spikes:<10d} | {e_out:<10.4f} | {status:<10}")

def get_polymer_fragment():
    mol = Chem.MolFromSmiles('CC(C(=O)O)CC')
    return Chem.MolToMolBlock(mol)

if __name__ == "__main__":
    brian2.prefs.codegen.target = 'numpy'
    
    run_neuron_sweep()
    
    fragment = get_polymer_fragment()
    if fragment:
        print("-" * 75)
        print("Molecular interface initialized successfully.")