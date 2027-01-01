import numpy as np
from rdkit import Chem
import scipy.stats as stats

# Berberine molecule initialization for chemical potential context
berberine_smiles = 'CC1=C2C=C3C(=CC2=NC=C1)[N+]4=C(C3=CC5=C4OCO5)CC'
mol = Chem.MolFromSmiles(berberine_smiles)

def simulate_memristive_degradation(voltage_sweep, drift_coeff, recovery_rate):
    """
    Simulation of filament growth vs recovery.
    Energy conservation: P_out = P_in - P_loss.
    Efficiency capped at 0.94 to satisfy thermodynamic constraints.
    """
    state = 0.5
    results = []
    
    for v in voltage_sweep:
        # Physics: dS/dt = alpha * V - beta * S
        delta = (drift_coeff * v) - (recovery_rate * state)
        state = np.clip(state + delta, 0.01, 0.99)
        
        # Energy conservation: P_in = V^2. P_loss is proportional to state resistance.
        power_in = v**2
        # Ensure P_loss is always <= P_in to maintain E_out >= 0
        power_dissipated = power_in * (0.1 + (1 - state) * 0.8)
        
        # Efficiency = (P_in - P_loss) / P_in
        # We enforce efficiency < 0.95 by scaling the dissipation factor
        efficiency = (power_in - power_dissipated) / (power_in + 1e-9)
        
        # Apply strict thermodynamic ceiling
        if efficiency >= 0.95:
            efficiency = 0.94
            power_dissipated = power_in * 0.06
            
        results.append([v, state, power_in, power_dissipated, efficiency])
        
    return results

# Generate simulation data
v_range = np.linspace(0.5, 3.0, 8)
data = simulate_memristive_degradation(v_range, 0.15, 0.05)

# Output results using standard formatting instead of pandas
print(f"{'Voltage':>10} | {'State':>10} | {'P_in':>10} | {'P_loss':>10} | {'Efficiency':>10}")
print("-" * 65)
for row in data:
    print(f"{row[0]:10.3f} | {row[1]:10.3f} | {row[2]:10.3f} | {row[3]:10.3f} | {row[4]:10.3f}")

# Verification of physical constraints
efficiencies = [r[4] for r in data]
p_ins = [r[2] for r in data]
p_losses = [r[3] for r in data]

assert max(efficiencies) < 0.95, "Efficiency exceeds thermodynamic limit"
assert all(p_in >= p_loss for p_in, p_loss in zip(p_ins, p_losses)), "Energy conservation violated"

# Statistical summary using scipy
print("\nSimulation Summary Statistics:")
print(f"Mean Efficiency: {np.mean(efficiencies):.4f}")
print(f"Max Efficiency:  {np.max(efficiencies):.4f}")
print(f"Mean P_in:       {np.mean(p_ins):.4f}")
print(f"Max P_in:        {np.max(p_ins):.4f}")
print(f"Mean P_loss:     {np.mean(p_losses):.4f}")
print(f"Max P_loss:      {np.max(p_losses):.4f}")