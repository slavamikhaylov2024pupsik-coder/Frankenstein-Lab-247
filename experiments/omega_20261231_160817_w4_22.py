import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

# E_in: Field energy (GV/m), E_out: Spike energy
def simulate_neural_crystal(field_gv_m, mol_smi):
    # Model chemical properties
    mol = Chem.MolFromSmiles(mol_smi)
    mw = Descriptors.MolWt(mol)
    
    # Physics: E_out = (Field_Energy * Efficiency) / Mass_Penalty
    efficiency = 0.85
    energy_in = (field_gv_m**2) * 1e-9
    energy_out = energy_in * efficiency * (1.0 / (np.log1p(mw)))
    
    # Spiking node simulation
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (-(v) + energy_out * b2.volt) / tau : volt
    '''
    return energy_out, mw

# Numerical Sweep
print("Field(GV/m) | Mol_Mass | E_out(a.u) | Status")
print("-" * 45)

field_vals = np.linspace(1, 6, 6)
smiles_list = ["CN(C)CCC1=CNC2=CC=CC=C12", "CC(C)CC(C)N", "C1=CC=C(C=C1)O", "C1=CC=C2C(=C1)C=CC2", "C1=CC=C(C=C1)N", "CN1C=C(C2=C1C=CC=C2)"]

for f, smi in zip(field_vals, smiles_list):
    e_out, mw = simulate_neural_crystal(f, smi)
    status = "STABLE" if e_out < 0.95 * (f**2 * 1e-9) else "CRITICAL"
    print(f"{f:.2f}        | {mw:.2f}   | {e_out:.6f}   | {status}")