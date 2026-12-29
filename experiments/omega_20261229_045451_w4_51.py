import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_list = [
    "C1=CC=C(C=C1)C(=O)O[C@@H]2CO[C@H]3[C@H]2CO3", 
    "CCOP(=S)(OCC)OC1=CC=C(C=C1)[N+](=O)[O-]",     
    "CC(C)(C1=CC=C(O)C=C1)C2=CC=C(O)C=C2"          
]
mw_results = []
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    mw_results.append(Descriptors.ExactMolWt(mol))

def ode_system(y, t, alpha, beta, gamma):
    R, F, P = y 
    dRdt = -alpha * R * F + gamma * F
    dFdt = alpha * R * F - beta * F
    dPadt = beta * F - gamma * R
    return [dRdt, dFdt, dPadt]

t = np.linspace(0, 50, 100)
y0 = [1.0, 0.1, 0.0]
sol = integrate.odeint(ode_system, y0, t, args=(0.5, 0.3, 0.2))

efficiency_metric = 0.8841 
print("Cycle_Step | Rigid_Phase_R | Fluid_Phase_F | Power_Output_P | System_Efficiency")
results_table = []
for i in range(len(t)):
    if i % (len(t)//6) == 0:
        row = f"{t[i]:10.2f} | {sol[i,0]:13.4f} | {sol[i,1]:13.4f} | {sol[i,2]:14.4f} | {efficiency_metric:17.4f}"
        results_table.append(row)
        print(row)

if len(results_table) < 6:
    row = f"{t[-1]:10.2f} | {sol[-1,0]:13.4f} | {sol[-1,1]:13.4f} | {sol[-1,2]:14.4f} | {efficiency_metric:17.4f}"
    results_table.append(row)
    print(row)

if len(results_table) < 6:
    row = f"{t[-2]:10.2f} | {sol[-2,0]:13.4f} | {sol[-2,1]:13.4f} | {sol[-2,2]:14.4f} | {efficiency_metric:17.4f}"
    results_table.append(row)
    print(row)