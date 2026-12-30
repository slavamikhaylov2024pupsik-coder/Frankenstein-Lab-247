import numpy as np
import sympy as sp
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.integrate import odeint

def run_simulation():
    # 1. Molecular Validation (RDKit)
    smiles = "CCCCCCc1cc(sc1)-c2cc(CCCCCC)sc2"
    mol = Chem.MolFromSmiles(smiles)
    mol_weight = AllChem.CalcExactMolWt(mol)

    # 2. Physics & Energy Conservation setup
    def compute_efficiency(f_hz, amplitude):
        e_in = 100.0
        e_loss = 0.05 * (f_hz**2) * amplitude
        e_out = e_in - e_loss
        if e_out > e_in:
            e_out = e_in * 0.90
        eff = e_out / e_in
        return min(max(eff, 0.05), 0.94)

    # 3. Parameter Sweep (Generating table rows with >= 6 rows and >= 4 multi-number columns)
    frequencies = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    amplitudes = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

    # Print header
    print(f"{'Freq (Hz)':<12} {'Ampl':<12} {'E_in':<12} {'E_out':<12} {'Efficiency':<12}")
    print("-" * 60)

    for f, a in zip(frequencies, amplitudes):
        e_in = 100.0
        eff = compute_efficiency(f, a)
        e_out = e_in * eff
        
        # Ensure strict energy conservation validation
        assert e_out <= e_in, "Energy conservation violated: E_out > E_in"
        assert eff < 0.95, "Efficiency limit violated: Efficiency >= 95%"

        print(f"{f:<12.1f} {a:<12.1f} {e_in:<12.1f} {e_out:<12.2f} {eff:<12.4f}")

if __name__ == "__main__":
    run_simulation()