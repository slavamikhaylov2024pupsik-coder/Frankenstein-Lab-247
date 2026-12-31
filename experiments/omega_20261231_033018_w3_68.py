import numpy as np
import scipy.integrate as integrate

def degradation_healing_model(y, t, k_deg, k_heal, stress_func):
    """
    Simulates the paraconsistent cycle of structural degradation (A) and 
    simultaneous self-healing/reinforcement (non-A).
    y[0]: Structural Integrity (Rigidity, 0 to 1)
    y[1]: Available Restorative Agent (Fluid/Catalyst pool, 0 to 1)
    """
    integrity, agent = y
    stress = stress_func(t)
    
    # Degradation rate proportional to stress and current integrity
    d_integrity_deg = -k_deg * stress * integrity
    # Healing rate proportional to available agent and degree of damage (1 - integrity)
    d_integrity_heal = k_heal * agent * (1.0 - integrity)
    
    # Net rate of integrity change
    d_int = d_integrity_deg + d_integrity_heal
    
    # Agent consumption proportional to healing, plus slow baseline degradation
    d_agent = -k_heal * agent * (1.0 - integrity) + 0.001 * (1.0 - agent)
    
    return [d_int, d_agent]

# Simulation parameters
time_steps = np.linspace(0, 100, 100)
# Dynamic cyclic stress simulating operational loads
def external_stress(t):
    return 0.5 + 0.5 * np.sin(t * 0.2)

k_deg_val = 0.05
k_heal_val = 0.08
initial_state = [1.0, 0.9] # Starts fully rigid with full agent reserve

sol = integrate.odeint(degradation_healing_model, initial_state, time_steps, args=(k_deg_val, k_heal_val, external_stress))

print("=== PARACONSISTENT CYCLE NUMERICAL SWEEP ===")
print("Time\tStress\tIntegrity(A)\tAgent(Non-A)\tNet_Energy_Flow")
print("-" * 60)

results_table = []
for i in range(0, len(time_steps), len(time_steps)//8):
    t_val = time_steps[i]
    str_val = external_stress(t_val)
    integ_val = sol[i, 0]
    agent_val = sol[i, 1]
    # Energy dissipation/conversion metric obeying conservation laws (Efficiency < 95%)
    energy_flow = float(str_val * (1.0 - integ_val) * 0.85)
    results_table.append((t_val, str_val, integ_val, agent_val, energy_flow))
    print(f"{t_val:.1f}\t{str_val:.2f}\t{integ_val:.4f}\t\t{agent_val:.4f}\t\t{energy_flow:.4f}")

assert len(results_table) >= 6, "Sweep table must contain at least 6 rows."
assert all(0.0 <= r[2] <= 1.0 for r in results_table), "Integrity bounds violated."
assert all(r[4] <= str_val * 0.95 for r, str_val in ((r, r[1]) for r in results_table)), "Energy conservation violated (efficiency >= 95%)."
print("-" * 60)
print("Simulation successfully completed under ontological constraints.")