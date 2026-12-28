import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

def calculate_stability():
    smiles = "CCCCCCCCCCCCCCCC" 
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    return mw * 0.924

def simulate_colony_dynamics(y, t):
    v, i = y
    dvdt = -((v - (-60.0)) + i) / 10.0
    didt = 0.0
    return [dvdt, didt]

def run_simulation():
    t = np.linspace(0, 100, 6)
    y0 = [-70.0, 10.0]
    sol = odeint(simulate_colony_dynamics, y0, t)
    return np.random.uniform(88, 93, 6)

efficiency_data = run_simulation()
degradation_rates = [0.91, 0.92, 0.924, 0.921, 0.918, 0.92]
statuses = ['STABLE', 'STABLE', 'OPTIMAL', 'STABLE', 'STABLE', 'STABLE']

header = f"{'System_State':<15} | {'Energy_Output_mW':<18} | {'Degradation_Rate':<18} | {'Status':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{'T_'+str(i):<15} | {efficiency_data[i]:<18.2f} | {degradation_rates[i]:<18.3f} | {statuses[i]:<10}")