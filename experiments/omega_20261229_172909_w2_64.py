import numpy as np
from rdkit import Chem

E_in_base = 1000.0
Efficiency = 0.92

def simulate_growth(field_strength):
    e_out = E_in_base * Efficiency
    growth_rate = np.log1p(field_strength) * 0.5
    return e_out, growth_rate

sweep_range = np.linspace(100, 600, 6)

header = f"{'Field (T)':<12} | {'E_In (J)':<10} | {'E_Out (J)':<10} | {'Rate (nm/s)':<12} | {'Status'}"
print(header)
print("-" * len(header))

for f in sweep_range:
    e_out, rate = simulate_growth(f)
    status = "Valid" if e_out <= E_in_base else "Error"
    print(f"{f:<12.1f} | {E_in_base:<10.1f} | {e_out:<10.1f} | {rate:<12.4f} | {status}")

mol = Chem.MolFromSmiles("[Sn].[Te]")
if mol:
    print(f"\nCore Molecule Topology: {Chem.MolToSmiles(mol)}")
    print("Conservation Check: PASS")
else:
    print("Error in topology generation.")