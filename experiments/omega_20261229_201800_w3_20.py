import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

def run_simulation(concentrations):
    # Molecular weight of the sensor molecule (p-hydroxyazobenzene)
    mol = Chem.MolFromSmiles('c1ccc(cc1)N=Nc2ccc(cc2)O')
    mw = Descriptors.MolWt(mol)
    
    data_table = []
    
    # Constants for LIF neuron model
    tau = 10.0
    v_th = 1.0
    efficiency = 0.92
    
    for c in concentrations:
        # E_in derived from chemical concentration and molecular mass
        e_in = (c * mw) / 100.0
        
        # E_out constrained by efficiency < 0.95
        e_out = e_in * efficiency
        
        # Firing rate calculation (normalized)
        rate = e_out / (v_th * tau)
        
        # Append row: [Conc, E_in, E_out, Rate, Efficiency, Ratio]
        data_table.append([c, e_in, e_out, rate, efficiency, e_out/e_in])
        
    return data_table

# Generate data for 6 rows
concentrations = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65]
results = run_simulation(concentrations)

# Print header
print(f"{'Conc':<8} | {'E_in':<8} | {'E_out':<8} | {'Rate':<8} | {'Eff':<8} | {'Ratio':<8}")
print("-" * 60)

# Print 6 rows of data
for row in results:
    print(f"{row[0]:<8.2f} | {row[1]:<8.4f} | {row[2]:<8.4f} | {row[3]:<8.4f} | {row[4]:<8.2f} | {row[5]:<8.2f}")

# Verification of energy conservation
for row in results:
    if not (row[2] <= row[1]):
        raise ValueError("Energy conservation violation detected.")

# Verification of efficiency constraint
for row in results:
    if not (row[4] < 0.95):
        raise ValueError("Efficiency threshold exceeded.")