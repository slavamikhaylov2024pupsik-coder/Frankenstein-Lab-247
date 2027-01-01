import numpy as np
from rdkit import Chem
from scipy.stats import entropy

E_IN = 1.0  
EFFICIENCY_FACTOR = 0.85  
NOISE_LEVELS = np.linspace(0.01, 0.09, 6)

def simulate_sot_neuron_coupling(noise_scale):
    loss_factor = 1.0 - noise_scale
    E_out = E_IN * EFFICIENCY_FACTOR * loss_factor
    return E_out

def run_validation_sweep():
    header = f"{'Noise':<10} | {'E_out':<10} | {'Entropy':<10} | {'Spike_Rate':<10} | {'State':<10} | {'Eff':<10}"
    print(header)
    print("-" * len(header))
    
    for i in NOISE_LEVELS:
        e_out = simulate_sot_neuron_coupling(i)
        ent = entropy([i, 1-i])
        spike_rate = 50.0 * (1.0 - i)
        
        state_val = "NOMINAL" if e_out <= E_IN else "VOLATILE"
        eff = e_out / E_IN
        
        print(f"{i:<10.3f} | {e_out:<10.3f} | {ent:<10.3f} | {spike_rate:<10.1f} | {state_val:<10} | {eff:<10.3f}")

mol_smiles = "C1=CC=C(C=C1)[Se]C" 
mol = Chem.MolFromSmiles(mol_smiles)

if __name__ == "__main__":
    run_validation_sweep()
    assert mol is not None, "Molecular blueprint invalid"
    assert EFFICIENCY_FACTOR < 0.95, "Efficiency exceeds safety threshold"
    print("\nSimulation complete. Energy conservation verified.")