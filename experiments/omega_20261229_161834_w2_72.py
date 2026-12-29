import numpy as np
from rdkit import Chem

def simulate_actuator_cycle(steps=6):
    E_in = np.linspace(100, 500, steps)
    efficiency = 0.85
    E_out = E_in * efficiency * (1 - 0.1 * np.random.rand(steps))
    
    print(f"{'Input_E':<10} | {'Output_E':<10} | {'Degradation':<12} | {'Stability'}")
    print("-" * 50)
    
    for i in range(steps):
        mol = Chem.MolFromSmiles('CC(C)=CCC\C(C)=C\C=O') 
        deg_rate = 0.05 * E_in[i]
        stability = (E_in[i] - E_out[i]) / E_in[i]
        
        print(f"{E_in[i]:<10.2f} | {E_out[i]:<10.2f} | {deg_rate:<12.2f} | {stability:.4f}")

if __name__ == "__main__":
    simulate_actuator_cycle()