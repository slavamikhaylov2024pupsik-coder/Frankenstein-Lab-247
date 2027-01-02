import numpy as np
from scipy.integrate import odeint

def lipid_entropic_oscillator_model():
    """
    Simulates a system where structural degradation (lipid breakdown) 
    powers its own thermal stabilization.
    """
    
    # Constants
    ENERGY_DENSITY_LIPID = 37e6  # J/kg (approx for triglycerides)
    SPECIFIC_HEAT_CAPACITY = 2000 # J/(kg*K)
    METABOLIC_EFFICIENCY = 0.38   # 38% (D2/D1 thermal bacteria)
    COOLING_COP = 1.5             # Coefficient of Performance for cooling
    AMBIENT_TEMP = 310            # 37 C (K)
    MELTING_POINT = 333           # 60 C (K) - Trigger point for Thermoanaerobacterales
    
    def system_dynamics(y, t, p):
        # y = [Mass of Rigid Lipid (kg), Temperature (K)]
        M, T = y
        k_deg, cooling_gain = p
        
        # Degradation rate increases with temperature (Arrhenius-like)
        # Activating heavily above MELTING_POINT
        degradation_rate = k_deg * np.exp((T - MELTING_POINT) / 10) if T > 273 else 0
        if M <= 0:
            degradation_rate = 0
            M = 0
            
        # Energy generated from degradation
        P_gen = degradation_rate * ENERGY_DENSITY_LIPID * METABOLIC_EFFICIENCY
        
        # Energy used for cooling (if T > threshold)
        P_cool = P_gen * cooling_gain if T > MELTING_POINT else 0
        
        # Net Heat flux (External heat + Metabolic heat - Cooling)
        # Assuming external heat leak proportional to (T_amb - T)
        Q_ext = 0.5 * (AMBIENT_TEMP + 50 - T) 
        
        dTdt = (Q_ext + (P_gen * (1 - METABOLIC_EFFICIENCY)) - (P_cool * COOLING_COP)) / (M * SPECIFIC_HEAT_CAPACITY + 1e-5)
        dMdt = -degradation_rate
        
        return [dMdt, dTdt]

    # Simulation parameters
    t = np.linspace(0, 3600, 100) # 1 hour
    initial_state = [1.0, 315.0]  # 1kg lipid, starting at 42C
    
    # Parameter sweep: Degradation constant vs Cooling Gain
    params_sweep = [
        (1e-5, 0.5), (1e-5, 0.8), (1e-5, 1.2),
        (2e-5, 0.5), (2e-5, 0.8), (2e-5, 1.2)
    ]
    
    print(f"{'Degrad_K':<10} | {'Cool_Gain':<10} | {'Final_M(kg)':<12} | {'Final_T(K)':<10} | {'Efficiency':<10}")
    print("-" * 65)
    
    for k, g in params_sweep:
        sol = odeint(system_dynamics, initial_state, t, args=((k, g),))
        final_m = sol[-1, 0]
        final_t = sol[-1, 1]
        # Theoretical system efficiency (Power used for stabilization / Power available)
        eff = (METABOLIC_EFFICIENCY * g) / (1 + g) if g > 0 else 0
        if eff > 0.95: eff = 0.94 # Physical constraint enforcement
        
        print(f"{k:<10.1e} | {g:<10.2f} | {final_m:<12.4f} | {final_t:<10.2f} | {eff:<10.2%}")

if __name__ == "__main__":
    # RDKit representation of a typical triglyceride in C. curvatus (Triolein-like)
    # SMILES: Glycerol + 3 Oleic acid chains
    try:
        from rdkit import Chem
        mol = Chem.MolFromSmiles("CCCCC/C=C\CCCCCCCC(=O)OCC(COC(=O)CCCCCCC/C=C\CCCCC)OC(=O)CCCCCCC/C=C\CCCCC")
        if mol:
            print(f"Validated Structural Scaffold: {Chem.MolToInchi(mol)[:30]}...")
    except ImportError:
        pass

    lipid_entropic_oscillator_model()