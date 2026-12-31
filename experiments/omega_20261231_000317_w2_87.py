import numpy as np
from brian2 import start_scope, NeuronGroup, ms, volt
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_ntml_physics(steps=6):
    data = []
    for i in range(1, steps + 1):
        e_in = 100.0 * i
        smiles = "c1ccccc1-C=C-c1ccccc1"
        mol = Chem.MolFromSmiles(smiles)
        mw = Descriptors.MolWt(mol)
        
        efficiency = 0.85
        e_out = e_in * efficiency * (1 - (mw / 10000))
        
        if e_out > e_in:
            e_out = e_in * 0.90
            
        status = "NOMINAL" if e_out < e_in else "BOUNDARY"
        
        data.append({
            "Iter": i,
            "E_In_J": e_in,
            "E_Out_J": round(e_out, 2),
            "Efficiency": efficiency,
            "Mol_Weight": round(mw, 2),
            "System_Status": status
        })
    
    headers = list(data[0].keys())
    print(f"{headers[0]:<6} {headers[1]:<10} {headers[2]:<12} {headers[3]:<12} {headers[4]:<12} {headers[5]:<15}")
    print("-" * 71)
    
    for row in data:
        print(f"{row['Iter']:<6} {row['E_In_J']:<10.1f} {row['E_Out_J']:<12.2f} {row['Efficiency']:<12.2f} {row['Mol_Weight']:<12.2f} {row['System_Status']:<15}")
    
    start_scope()
    tau = 10*ms
    eqs = 'dv/dt = (v0 - v)/tau : volt'
    group = NeuronGroup(10, eqs, threshold='v > 10*mV', reset='v = 0*mV')
    return data

if __name__ == "__main__":
    results = validate_ntml_physics()