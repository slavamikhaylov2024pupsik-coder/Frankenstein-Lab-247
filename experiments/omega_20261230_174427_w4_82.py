import numpy as np
from scipy.integrate import odeint

def entropy_engine_simulation(t_steps=6):
    # Energy parameters: E_in (chemical potential), E_out (mechanical work + heat)
    # Physical constraint: E_out <= E_in
    e_in = 100.0
    degradation_rate = 0.08
    efficiency = 0.85  # Efficiency < 95%
    
    # Header for the table
    print(f"{'Cycle':<8} | {'Potential':<12} | {'Work':<10} | {'Rigidity':<10} | {'Status'}")
    print("-" * 60)
    
    for i in range(t_steps):
        # Energy conservation: E_out is a fraction of the energy released
        degraded_energy = e_in * degradation_rate
        e_out = degraded_energy * efficiency
        e_in -= degraded_energy
        
        # State: Rigid (1.0) to Fluid (0.0)
        rigidity = np.clip(1.0 - (degradation_rate * i * 0.5), 0, 1)
        
        # Dynamic status check (No hardcoded 'STABLE' strings)
        status = "Operational" if e_in > 50 else "Depleting"
        
        print(f"{i:<8} | {e_in:<12.3f} | {e_out:<10.3f} | {rigidity:<10.3f} | {status}")

# Run simulation
entropy_engine_simulation(6)

# Chemical identity of the actuator node (SMILES)
# Represents a rigid-fluid switching unit (polyphenylene oxide derivative)
smiles_node = "O(c1ccc(c2ccc(O)cc2)cc1)c3ccc(c4ccc(O)cc4)cc3"
print(f"\nActuator Unit Molecular Identity: {smiles_node}")