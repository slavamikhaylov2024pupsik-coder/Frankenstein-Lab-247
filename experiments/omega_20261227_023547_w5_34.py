import numpy as np
from scipy.optimize import minimize

# 1. Параметры модели квантового закона контакта и реактора ZrTe5
def quantum_contact_fusion_rate(E_keV, strain, T_eff):
    s_wave_factor = 1.0 / (1.0 + np.exp(-strain))
    gamov_term = np.exp(-np.pi * np.sqrt(0.1 / (E_keV + 1e-6)))
    fusion_yield =