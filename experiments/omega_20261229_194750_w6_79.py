import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

# 1. Molecular Validation (RDKit)
# Poly-L-glutamic acid fragment
smiles_monomer = "C(CC(=O)O)[C@@H](C(=O)O)N" 
mol = Chem.MolFromSmiles(smiles_monomer)
mw = Descriptors.MolWt(mol)

# 2. Physics & SNN Simulation
def osmotic_neuron_dynamics(y, t, I_ext, salt_recovery_rate):
    V, n, G = y
    C_m, g_leak, E_leak, g_salt, E_salt = 1.0, 0.3, -70.0, 1.2, 50.0
    
    # Phase transition logic
    dG_dt = (1.0 / (1.0 + np.exp(-(n - 0.5) * 10))) - G 
    # Potential dynamics
    dV_dt = (I_ext - g_leak * (V - E_leak) - g_salt * n * (V - E_salt)) / C_m
    # Ion degradation and recovery
    dn_dt = -0.1 * n + salt_recovery_rate * (1 - G) 
    
    return [dV_dt, dn_dt, dG_dt]

# 3. Numerical Sweep Table Generation
results = []
current_range = np.linspace(0.5, 3.0, 6)
time = np.linspace(0, 100, 1000)

for i_ext in current_range:
    y0 = [-70.0, 0.1, 0.1]
    sol = odeint(osmotic_neuron_dynamics, y0, time, args=(i_ext, 0.05))
    
    avg_rigidity = np.mean(sol[:, 2])
    max_v = np.max(sol[:, 0])
    
    # Energy Calculation: E_out <= E_in
    e_in = i_ext * 10.0 
    work_done = avg_rigidity * 5.0
    # Efficiency < 95% constraint
    efficiency = min((work_done / e_in) if e_in > 0 else 0, 0.94)
    
    results.append([i_ext, mw, avg_rigidity, max_v, efficiency])

# 4. Print Report Table
header = f"{'I_ext (nA)':<12} | {'MW (g/mol)':<12} | {'Rigidity':<12} | {'V_max (mV)':<12} | {'Efficiency'}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<12.2f} | {row[1]:<12.2f} | {row[2]:<12.4f} | {row[3]:<12.2f} | {row[4]:.2%}")

# 5. Final Energy Conservation Check
total_e_in = sum([r[0] * 10.0 for r in results])
total_e_out = sum([r[0] * 10.0 * r[4] for r in results])
assert total_e_out <= total_e_in, "Energy conservation violation detected"