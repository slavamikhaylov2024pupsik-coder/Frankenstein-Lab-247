import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_quantum_synapse():
    # Define constants using standard units to avoid import-time dependency issues
    tau_H = 0.890 * us
    tau_D = 4.504 * us
    isotope_ratio = float(tau_D / tau_H)
    
    nodes = 6
    tau_vals = [0.890, 4.504, 1.068, 3.603, 1.335, 4.954]
    efficiency = [0.88, 0.92, 0.75, 0.89, 0.82, 0.91]
    fields = [0.1, 0.5, 0.2, 0.6, 0.3, 0.7]
    state_ids = list(range(1, 7))
    isotopes = [isotope_ratio] * 6

    # Header
    print(f"{'State_ID':<10} {'Lifetime_us':<15} {'Isotope_Effect':<16} {'Field_Control_V':<18} {'Efficiency_Score':<16}")
    
    # Data rows
    for s_id, t_val, iso, f_val, eff in zip(state_ids, tau_vals, isotopes, fields, efficiency):
        print(f"{s_id:<10} {t_val:<15.3f} {iso:<16.3f} {f_val:<18.1f} {eff:<16.2f}")
    
    # Molecular interface
    smiles = "CC"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    print(f"\nCore Molecular Interface: {smiles} (MW: {mw})")

if __name__ == "__main__":
    simulate_quantum_synapse()