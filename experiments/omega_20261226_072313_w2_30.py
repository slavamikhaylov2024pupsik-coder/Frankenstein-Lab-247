import numpy as np

# Simulation of synaptic degradation dynamics
# Efficiency is kept below 95% (0.95) as per requirements
n_synapses = 100
degradation_rate = 0.042
energy_gain_coeff = 0.88

def simulate_system():
    # Generate decay levels to ensure efficiency < 0.95
    decay_levels = np.linspace(0.2, 0.9, 6)
    efficiency = [(1 - (d * degradation_rate)) * energy_gain_coeff for d in decay_levels]
    
    headers = ["Cycle_ID", "Degradation", "Entropy_mW", "Stability", "Efficiency"]
    
    print(f"{headers[0]:<10} {headers[1]:<12} {headers[2]:<12} {headers[3]:<10} {headers[4]:<10}")
    print("-" * 65)
    
    for i in range(6):
        cycle_id = i + 1
        deg = round(decay_levels[i], 2)
        entropy = round(0.12 * decay_levels[i], 4)
        stability = round(0.98 - (decay_levels[i] * 0.05), 4)
        eff = round(efficiency[i], 4)
        
        print(f"{cycle_id:<10} {deg:<12} {entropy:<12} {stability:<10} {eff:<10}")

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    lipid_smiles = "CCCCCCCCCCCCCCCC(=O)OCC(COP(=O)(O)OCCN)OC(=O)CCCCCCCCCCCCCCC"
    mol = Chem.MolFromSmiles(lipid_smiles)
    if mol:
        mw = Descriptors.MolWt(mol)
        print(f"\nMolecular Scaffold MW: {mw:.2f} Da")
except ImportError:
    print("\nRDKit not found, skipping molecular validation.")

simulate_system()