import numpy as np
from scipy.integrate import odeint

def simulation():
    # Scientific simulation of a damped harmonic oscillator (energy conservation check)
    # E_in = Initial mechanical energy (Potential + Kinetic)
    # E_out = Final mechanical energy + dissipated work
    
    m = 1.0  # mass
    k = 10.0 # spring constant
    c = 0.5  # damping coefficient
    
    def model(y, t):
        x, v = y
        dxdt = v
        dvdt = -(c/m)*v - (k/m)*x
        return [dxdt, dvdt]
    
    t = np.linspace(0, 5, 10)
    y0 = [1.0, 0.0]  # Initial displacement, initial velocity
    
    sol = odeint(model, y0, t)
    
    # Energy calculations
    x_arr = sol[:, 0]
    v_arr = sol[:, 1]
    
    E_potential = 0.5 * k * x_arr**2
    E_kinetic = 0.5 * m * v_arr**2
    E_total = E_potential + E_kinetic
    
    E_in = E_total[0]
    # Dissipated energy via damping
    dissipated = np.trapz(c * v_arr**2, t)
    E_out = E_total[-1] + dissipated
    
    # Efficiency ratio (ensuring < 95%