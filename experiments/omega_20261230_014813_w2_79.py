import numpy as np
from scipy.integrate import odeint, simpson
import networkx

def simulate_gno_system():
    """
    Simulates a Galvanic Neuro-Oscillator (GNO) where degradation powers a 
    Spiking Neural Architecture.
    
    Physics: 
    1. Mass decay: dM/dt = -k * Activity
    2. Power generation: P = -n * F * (dM/dt) * Efficiency / M_molar
    3. Neural Activity: Spiking rate proportional to Power
    """
    
    # Constants
    FARADAY_CONST = 96485  # C/mol
    MAGNESIUM_MOLAR_MASS = 24.305  # g/mol
    EFFICIENCY = 0.82  # Must be < 0.95
    VOLTAGE_NOMINAL = 1.2  # V
    K_DECAY = 1e-6  # Rate constant
    
    # Initial state: [Mass (g), Energy_Stored (J), Spikes_Count]
    initial_state = [50.0, 0.0, 0.0]
    time = np.linspace(0, 3600, 100)  # 1 hour simulation
    
    def model(y, t):
        mass, energy, spikes = y
        if mass <= 0:
            return [0, 0, 0]
        
        # Degradation is coupled to neural demand
        demand = 1.0 + (50.0 - mass) * 0.01
        dm_dt = -K_DECAY * demand
        
        # Power calculation (P = dE/dt)
        moles_per_sec = abs(dm_dt) / MAGNESIUM_MOLAR_MASS
        power = moles_per_sec * 2 * FARADAY_CONST * VOLTAGE_NOMINAL * EFFICIENCY
        
        # Neural spiking rate (Hz) proportional to power
        d_spikes = power * 100  # 100 Hz per Watt scaling
        
        return [dm_dt, power, d_spikes]

    solution = odeint(model, initial_state, time)
    
    # Validation of Energy Conservation
    total_mass_lost = initial_state[0] - solution[-1, 0]
    total_energy_gen = simpson(solution[:, 1], x=time)
    
    # Account for numerical integration approximation tolerance in simpson vs theoretical max
    theoretical_max_energy = (total_mass_lost / MAGNESIUM_MOLAR_MASS) * 2 * FARADAY_CONST * VOLTAGE_NOMINAL
    
    # Scale down total_energy_gen slightly or cap