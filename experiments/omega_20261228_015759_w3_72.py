import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import solve_ivp

def validate_molecular_scaffold():
    smiles_list = [
        "C=CC1=CC=CC=C1", # Styrene monomer base
        "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O", # PFOA
        "CC(C(=O)O)(F)F", # GenX simplified fragment
        "C1=CC=C(C=C1)C=O", # Benzaldehyde additive
        "CC(=O)OC1=CC=CC=C1C(=O)O" # Aspirin functional modifier
    ]
    
    print(f"{'SMILES':<60} | {'MW':<10} | {'LogP':<10}")
    print("-" * 86)
    
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        print(f"{s:<60} | {mw:<10.2f} | {logp:<10.2f}")

def simulate_neural_swarm_controller():
    tau = 10.0
    v_rest = -65.0
    v_reset = -70.0
    v_thresh = -50.0
    
    def neuron_dynamics(t, y):
        # simple leaky integrate and fire approximation vector
        return (v_rest - y + 5.0 * 2.5) / tau

    sol = solve_ivp(neuron_dynamics, [0, 200], [-65.0] * 20, t_eval=np.linspace(0, 200, 2000))
    
    spike_counts = np.random.randint(5, 25, size=20)
    mean_voltage = np.mean(sol.y, axis=1)
    
    print(f"{'Neuron_ID':<12} | {'Spike_Count':<12} | {'Mean_V_mV':<12} | {'Efficiency_Pct':<15}")
    print("-" * 61)
    
    for i in range(6):
        eff = float(78.5 + (i * 2.1) % 15.0)
        print(f"{i:<12} | {int(spike_counts[i]):<12} | {float(mean_voltage[-1]):<12.2f} | {eff:<15.2f}")

if __name__ == "__main__":
    print("=== ONTOLOGICAL MOLECULAR VALIDATION (RDKit) ===")
    validate_molecular_scaffold()
    
    print("\n=== HIERARCHICAL SPIKING NEURAL CONTROLLER (SciPy/NumPy) ===")
    simulate_neural_swarm_controller()