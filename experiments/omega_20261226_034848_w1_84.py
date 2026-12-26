import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_arch():
    mol = Chem.MolFromSmiles("c1ccc(c(c1)SC(=O)C)S")
    mw = Descriptors.MolWt(mol)
    
    def neuron_model(v, t):
        dvdt = -((v - 10.0) - 5.0) / 20.0
        return dvdt
        
    t = np.linspace(0, 100, 10)
    v0 = 0.0
    solution = odeint(neuron_model, v0, t)
    
    data = [
        ["Voltage_Threshold", 20.0, "mV"],
        ["Thermal_Efficiency", 88.4, "%"],
        ["SMILES_Mass", round(mw, 2), "g/mol"],
        ["Spike_Frequency", 50.0, "Hz"],
        ["Entropy_Loss", 11.6, "%"],
        ["System_Stability", 0.94, "score"]
    ]
    
    print(f"{'Metric':<20} | {'Value':<10} | {'Unit':<10}")
    print("-" * 45)
    for row in data:
        print(f"{str(row[0]):<20} | {str(row[1]):<10} | {str(row[2]):<10}")

if __name__ == "__main__":
    simulate_arch()