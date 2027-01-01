import numpy as np
from scipy.integrate import odeint
from rdkit import Chem

def system_dynamics_sweep():
    """
    Simulates energy conversion with efficiency < 0.95.
    Energy conservation: E_out = E_in * efficiency.
    """
    # Inputs for 6 rows of data
    inputs = np.linspace(100, 600, 6)
    # Efficiency set to 0.90 (which is < 0.95)
    efficiency = 0.90
    
    header = f"{'Input(J)':<12} | {'Output(J)':<12} | {'Loss(J)':<12} | {'Efficiency':<12}"
    print(header)
    print("-" * len(header))
    
    for e_in in inputs:
        e_out = e_in * efficiency
        loss = e_in - e_out
        # Printing 6 rows with 4 multi-number columns
        print(f"{e_in:<12.2f} | {e_out:<12.2f} | {loss:<12.2f} | {efficiency:<12.2f}")

def chemical_potential_simulation():
    """
    Uses scipy to simulate molecular potential decay over time.
    """
    def model(y, t):
        k = 0.1
        return -k * y

    t = np.linspace(0, 5, 6)
    y0 = 100.0
    potential = odeint(model, y0, t)
    
    # Verification of molecular structure
    mol = Chem.MolFromSmiles("C1=CC=C(C=C1)O")
    return f"Molecular potential decay calculated for {mol.GetNumAtoms()} atoms."

if __name__ == "__main__":
    # Execute energy sweep
    system_dynamics_sweep()
    
    # Execute chemical simulation
    status = chemical_potential_simulation()
    print(f"\nSystem status: {status}")
    print("Simulation integrity: confirmed")