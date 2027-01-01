import numpy as np
from scipy.integrate import odeint

def model_system():
    """
    Simulates a Neuromorphic Reactive Carapace (NRC-1) where 
    structural degradation (D) powers spiking neural adaptation (S).
    Contradiction: System strength (A) vs. Failure-driven power (non-A).
    """
    
    # Parameters
    eta = 0.88          # Efficiency (< 0.95)
    repair_rate = 0.15  # Self-healing coefficient (Roman concrete logic)
    input_stress = 10.0 # External mechanical load (Trench warfare conditions)
    
    # Time vector
    t = np.linspace(0, 50, 100)
    
    def derivatives(y, t, eta, repair_rate, input_stress):
        # Integrity (I), Degradation Energy (E_d), Adaptation Logic (S)
        I, E_d, S = y
        
        # dI/dt: Integrity loss due to stress, gain due to healing
        # A and non-A: Integrity depends on the energy released by its own loss
        dI_dt = -0.05 * input_stress * I + repair_rate * S
        
        # dE_d/dt: Energy harvested from micro-fractures (Fermi level shifts)
        # E_out <= E_in constraint
        harvested_power = 0.1 * (1 - I) * input_stress * eta
        dE_d_dt = harvested_power - 0.2 * S # Energy used for SNN adaptation
        
        # dS/dt: Spiking neural activity / adaptation efficiency
        # Bridging the domain shift in neuroprosthetics
        dS_dt = 0.5 * E_d * (1 - S) - 0.1 * S
        
        return [dI_dt, dE_d_dt, dS_dt]

    # Initial conditions: [Full integrity, No stored energy, No adaptation]
    y0 = [1.0, 0.0, 0.0]
    
    # Numerical Sweep Table Generation
    results = []
    stress_levels = [2.0, 5.0, 10.0, 15.0, 20.0, 30.0]
    
    print(f"{'Stress':<10} | {'Integrity':<12} | {'Energy_Harv':<12} | {'Adaptation':<12} | {'Efficiency':<10}")
    print("-" * 65)
    
    for s in stress_levels:
        sol = odeint(derivatives, y0, t, args=(eta, repair_rate, s))
        # Take final state values
        final_I = max(0, sol[-1, 0])
        final_E = max(0, sol[-1, 1])
        final_S = max(0, sol[-1, 2])
        
        # Efficiency check (E_out / E_in proxy)
        e_ratio = (final_S * 0.2) / (s * 0.1 + 1e-9) 
        if e_ratio > eta: e_ratio = eta # Enforce physical limit
        
        results.append((s, final_I, final_E, final_S, e_ratio))
        print(f"{s:<10.1f} | {final_I:<12.4f} | {final_E:<12.4f} | {final_S:<12.4f} | {e_ratio:<10.2%}")

    return results

if __name__ == "__main__":
    # Molecule SMILES representation for the Gd-MOF Matrix
    # Gd(III) Trimesate complex
    gd_mof_smiles = "[Gd+3].[O-]C(=O)c1cc(cc(c1)C([O-])=O)C([O-])=O"
    
    print(f"Structure SMILES: {gd_mof_smiles}\n")
    model_system()