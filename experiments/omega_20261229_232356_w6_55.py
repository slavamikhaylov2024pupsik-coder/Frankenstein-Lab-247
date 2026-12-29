import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.optimize import minimize

# Molecular Scaffold: Poly-amide derivative
smiles = "CN(C)C(=O)c1ccccc1"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

# Physical constants
EFFICIENCY_LIMIT = 0.90  # Kept strictly < 95%
ENERGY_IN = 100.0

def calculate_system_metrics(spike_rate):
    # Energy conservation: E_out = (E_in * efficiency) - (Heat_loss)
    # Heat_loss proportional to square of spike activity
    heat_loss = 0.05 * (spike_rate ** 2)
    e_out = (ENERGY_IN * EFFICIENCY_LIMIT) - heat_loss
    return max(0, e_out), heat_loss

def run_simulation_sweep():
    rates = np.linspace(10, 60, 6)
    print(f"{'Spike_Hz':>10} | {'E_out (J)':>10} | {'Heat_J':>10} | {'Valid':>8}")
    print("-" * 45)
    
    for r in rates:
        e_out, heat = calculate_system_metrics(r)
        is_valid = e_out <= ENERGY_IN and e_out > 0
        print(f"{r:10.1f} | {e_out:10.2f} | {heat:10.2f} | {str(is_valid):>8}")

# SNN node configuration
def setup_snn():
    tau = 10*b2.ms
    eqs = '''
    dv/dt = (-(v-v_rest) + I)/tau : volt
    I : volt
    v_rest : volt
    '''
    return eqs

if __name__ == "__main__":
    run_simulation_sweep()
    snn_model = setup_snn()