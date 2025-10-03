# -AeroPy---UAV-Flight-Dynamics-Simulator-.-This-is-a-complete-Python-based-simulation-
"AeroPy - UAV Flight Dynamics Simulator". This is a complete Python-based simulation framework for unmanned aerial vehicle (UAV) flight dynamics.

Examples

See the examples/ directory for detailed usage examples.

```

### 2. requirements.txt
```

numpy>=1.21.0
scipy>=1.7.0
matplotlib>=3.5.0
plotly>=5.0.0
pytest>=6.0.0

```

### 3. setup.py
```python
from setuptools import setup, find_packages

setup(
    name="aeropy",
    version="0.1.0",
    description="UAV Flight Dynamics Simulator",
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[
        'numpy>=1.21.0',
        'scipy>=1.7.0',
        'matplotlib>=3.5.0',
        'plotly>=5.0.0',
    ],
    python_requires='>=3.8',
)
```

4. src/aeropy/init.py

```python
"""
AeroPy - UAV Flight Dynamics Simulator
"""

__version__ = "0.1.0"
__author__ = "AeroPy Team"

from .core.aircraft import FixedWingUAV, Quadcopter
from .core.atmosphere import StandardAtmosphere
from .dynamics.eom import SixDOF

__all__ = ['FixedWingUAV', 'Quadcopter', 'StandardAtmosphere', 'SixDOF']
```

5. src/aeropy/core/constants.py

```python
import numpy as np

# Physical constants
GRAVITY = 9.80665  # m/s²
RHO_SEA_LEVEL = 1.225  # kg/m³
R_GAS = 287.05  # J/(kg·K)
GAMMA_AIR = 1.4  # Specific heat ratio
TEMP_SEA_LEVEL = 288.15  # K
PRESSURE_SEA_LEVEL = 101325.0  # Pa

# Conversion factors
DEG2RAD = np.pi / 180.0
RAD2DEG = 180.0 / np.pi
FT2M = 0.3048
M2FT = 1 / FT2M
KTS2MS = 0.514444
MS2KTS = 1 / KTS2MS
```

6. src/aeropy/core/atmosphere.py

```python
import numpy as np
from .constants import *

class StandardAtmosphere:
    """ICAO Standard Atmosphere Model"""
    
    def __init__(self):
        self.layers = [
            {'h_base': 0, 'T_base': 288.15, 'a': -0.0065, 'name': 'Troposphere'},
            {'h_base': 11000, 'T_base': 216.65, 'a': 0.0, 'name': 'Tropopause'},
            {'h_base': 20000, 'T_base': 216.65, 'a': 0.001, 'name': 'Stratosphere'},
            {'h_base': 32000, 'T_base': 228.65, 'a': 0.0028, 'name': 'Stratosphere'}
        ]
    
    def get_properties(self, altitude):
        """
        Calculate atmospheric properties at given altitude
        """
        h = altitude
        
        # Find appropriate layer
        layer = None
        for l in reversed(self.layers):
            if h >= l['h_base']:
                layer = l
                break
        
        if layer is None:
            layer = self.layers[0]
        
        h_base = layer['h_base']
        T_base = layer['T_base']
        a = layer['a']
        
        # Temperature
        T = T_base + a * (h - h_base)
        
        # Pressure and density
        if a == 0:  # Isothermal layer
            p = PRESSURE_SEA_LEVEL * np.exp(-GRAVITY * (h - h_base) / (R_GAS * T_base))
        else:  # Gradient layer
            exponent = -GRAVITY / (a * R_GAS)
            p = PRESSURE_SEA_LEVEL * (T / T_base) ** exponent
        
        # Density from ideal gas law
        rho = p / (R_GAS * T)
        
        # Speed of sound
        a_sound = np.sqrt(GAMMA_AIR * R_GAS * T)
        
        return {
            'temperature': T,
            'pressure': p,
            'density': rho,
            'speed_of_sound': a_sound
        }
    
    def density(self, altitude):
        return self.get_properties(altitude)['density']
```

7. src/aeropy/core/aircraft.py

```python
import numpy as np
from .atmosphere import StandardAtmosphere

class Aircraft:
    """Base aircraft class"""
    
    def __init__(self, mass, wing_area, wingspan):
        self.mass = mass  # kg
        self.wing_area = wing_area  # m²
        self.wingspan = wingspan  # m
        self.atmosphere = StandardAtmosphere()
        
        # Inertia tensor (simplified)
        self.Ixx = 1.0
        self.Iyy = 1.0
        self.Izz = 1.0
        self.Ixz = 0.0
        
    def get_inertia_tensor(self):
        return np.array([
            [self.Ixx, 0, -self.Ixz],
            [0, self.Iyy, 0],
            [-self.Ixz, 0, self.Izz]
        ])

class FixedWingUAV(Aircraft):
    """Fixed-wing UAV configuration"""
    
    def __init__(self):
        # Small UAV parameters
        super().__init__(
            mass=2.0,  # kg
            wing_area=0.6,  # m²
            wingspan=1.8  # m
        )
        
        # Aerodynamic coefficients
        self.CL0 = 0.3
        self.CLa = 5.0  # per radian
        self.CD0 = 0.03
        self.CDa = 0.3  # per radian
        self.Cm0 = 0.0
        self.Cma = -2.0  # per radian
        
        # Control derivatives
        self.CLde = 0.1  # elevator
        self.Cmde = -0.5
        
        # Propulsion
        self.max_thrust = 25.0  # N
        
    def aerodynamic_coefficients(self, alpha, elevator=0.0):
        """Calculate aerodynamic coefficients"""
        CL = self.CL0 + self.CLa * alpha + self.CLde * elevator
        CD = self.CD0 + self.CDa * alpha**2
        Cm = self.Cm0 + self.Cma * alpha + self.Cmde * elevator
        
        return CL, CD, Cm

class Quadcopter(Aircraft):
    """Quadcopter UAV configuration"""
    
    def __init__(self):
        super().__init__(
            mass=1.2,  # kg
            wing_area=0.0,  # Not applicable
            wingspan=0.4  # rotor-to-rotor distance
        )
        
        self.rotor_radius = 0.1  # m
        self.max_thrust_per_rotor = 8.0  # N
        self.rotor_count = 4
        
    def max_total_thrust(self):
        return self.max_thrust_per_rotor * self.rotor_count
```

8. src/aeropy/core/forces.py

```python
import numpy as np
from .constants import *

class AerodynamicForces:
    """Calculate aerodynamic forces and moments"""
    
    @staticmethod
    def compute_forces(aircraft, state, controls, atmosphere):
        """
        Compute aerodynamic forces and moments
        state: [u, v, w, p, q, r, phi, theta, psi, x, y, z]
        controls: [elevator, aileron, rudder, throttle]
        """
        # Extract state variables
        u, v, w = state[0:3]
        phi, theta, psi = state[6:9]
        altitude = -state[11]  # z points down
        
        # Airspeed and angle of attack
        V = np.sqrt(u**2 + v**2 + w**2)
        alpha = np.arctan2(w, u) if V > 0.1 else 0.0
        beta = np.arcsin(v / V) if V > 0.1 else 0.0
        
        # Atmospheric properties
        rho = atmosphere.density(altitude)
        qbar = 0.5 * rho * V**2  # Dynamic pressure
        
        # Aerodynamic coefficients
        elevator = controls[0]
        CL, CD, Cm = aircraft.aerodynamic_coefficients(alpha, elevator)
        
        # Lift and drag forces (wind axes)
        L = qbar * aircraft.wing_area * CL
        D = qbar * aircraft.wing_area * CD
        
        # Convert to body axes
        Fx_aero = -D * np.cos(alpha) + L * np.sin(alpha)
        Fz_aero = -D * np.sin(alpha) - L * np.cos(alpha)
        
        # Side force (simplified)
        Fy_aero = qbar * aircraft.wing_area * (-0.1 * beta)
        
        # Moments (simplified)
        Mx = qbar * aircraft.wing_area * aircraft.wingspan * (-0.1 * controls[1])  # Aileron
        My = qbar * aircraft.wing_area * aircraft.wingspan * Cm  # Pitch
        Mz = qbar * aircraft.wing_area * aircraft.wingspan * (-0.05 * controls[2])  # Rudder
        
        # Thrust force
        thrust = controls[3] * aircraft.max_thrust
        Fx_thrust = thrust
        Fy_thrust = 0.0
        Fz_thrust = 0.0
        
        # Total forces and moments
        F_total = np.array([Fx_aero + Fx_thrust, Fy_aero + Fy_thrust, Fz_aero + Fz_thrust])
        M_total = np.array([Mx, My, Mz])
        
        return F_total, M_total

class GravityForces:
    """Calculate gravitational forces"""
    
    @staticmethod
    def compute_forces(aircraft, state):
        """Compute gravitational forces in body axes"""
        phi, theta, _ = state[6:9]
        
        # Gravity in body axes
        g_x = -GRAVITY * np.sin(theta)
        g_y = GRAVITY * np.cos(theta) * np.sin(phi)
        g_z = GRAVITY * np.cos(theta) * np.cos(phi)
        
        F_gravity = aircraft.mass * np.array([g_x, g_y, g_z])
        M_gravity = np.zeros(3)  # Gravity doesn't create moments about CG
        
        return F_gravity, M_gravity
```

9. src/aeropy/dynamics/eom.py

```python
import numpy as np
from scipy.integrate import solve_ivp
from ..core.forces import AerodynamicForces, GravityForces
from ..core.constants import *

class SixDOF:
    """6-Degree of Freedom Equations of Motion"""
    
    def __init__(self, aircraft, dt=0.01):
        self.aircraft = aircraft
        self.dt = dt
        self.atmosphere = aircraft.atmosphere
        
    def derivatives(self, t, state, controls):
        """
        Compute state derivatives
        state: [u, v, w, p, q, r, phi, theta, psi, x, y, z]
        """
        # Extract state components
        u, v, w = state[0:3]
        p, q, r = state[3:6]
        phi, theta, psi = state[6:9]
        
        # Compute forces and moments
        F_aero, M_aero = AerodynamicForces.compute_forces(
            self.aircraft, state, controls, self.atmosphere
        )
        F_gravity, _ = GravityForces.compute_forces(self.aircraft, state)
        
        F_total = F_aero + F_gravity
        M_total = M_aero
        
        # Mass and inertia
        m = self.aircraft.mass
        I = self.aircraft.get_inertia_tensor()
        I_inv = np.linalg.inv(I)
        
        # Force equations (Body axes)
        u_dot = F_total[0]/m + r*v - q*w
        v_dot = F_total[1]/m + p*w - r*u
        w_dot = F_total[2]/m + q*u - p*v
        
        # Moment equations
        omega = np.array([p, q, r])
        M_cross = np.cross(omega, I @ omega)
        omega_dot = I_inv @ (M_total - M_cross)
        p_dot, q_dot, r_dot = omega_dot
        
        # Kinematic equations (Euler angles)
        phi_dot = p + (q*np.sin(phi) + r*np.cos(phi)) * np.tan(theta)
        theta_dot = q*np.cos(phi) - r*np.sin(phi)
        psi_dot = (q*np.sin(phi) + r*np.cos(phi)) / np.cos(theta)
        
        # Navigation equations (NED frame)
        # Rotation matrix from body to NED
        R = np.array([
            [np.cos(theta)*np.cos(psi), 
             np.sin(phi)*np.sin(theta)*np.cos(psi) - np.cos(phi)*np.sin(psi),
             np.cos(phi)*np.sin(theta)*np.cos(psi) + np.sin(phi)*np.sin(psi)],
            
            [np.cos(theta)*np.sin(psi),
             np.sin(phi)*np.sin(theta)*np.sin(psi) + np.cos(phi)*np.cos(psi),
             np.cos(phi)*np.sin(theta)*np.sin(psi) - np.sin(phi)*np.cos(psi)],
            
            [-np.sin(theta),
             np.sin(phi)*np.cos(theta),
             np.cos(phi)*np.cos(theta)]
        ])
        
        vel_body = np.array([u, v, w])
        pos_dot = R @ vel_body
        
        # Combine all derivatives
        state_dot = np.zeros(12)
        state_dot[0:3] = [u_dot, v_dot, w_dot]  # Body velocities
        state_dot[3:6] = [p_dot, q_dot, r_dot]  # Body rates
        state_dot[6:9] = [phi_dot, theta_dot, psi_dot]  # Euler angles
        state_dot[9:12] = pos_dot  # NED position
        
        return state_dot
    
    def simulate(self, initial_state, controls_func, duration, **kwargs):
        """
        Run simulation
        controls_func: function that returns controls given time and state
        """
        t_span = (0, duration)
        t_eval = np.arange(0, duration, self.dt)
        
        def wrapped_derivatives(t, state):
            controls = controls_func(t, state)
            return self.derivatives(t, state, controls)
        
        solution = solve_ivp(
            wrapped_derivatives,
            t_span,
            initial_state,
            t_eval=t_eval,
            method='RK45',
            **kwargs
        )
        
        return solution.t, solution.y
```

10. src/aeropy/dynamics/controllers.py

```python
import numpy as np

class PIDController:
    """Proportional-Integral-Derivative Controller"""
    
    def __init__(self, kp, ki, kd, dt, limits=(-1.0, 1.0)):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.dt = dt
        self.limits = limits
        
        self.integral = 0.0
        self.previous_error = 0.0
        
    def update(self, setpoint, measurement):
        error = setpoint - measurement
        
        # Proportional
        p_term = self.kp * error
        
        # Integral
        self.integral += error * self.dt
        i_term = self.ki * self.integral
        
        # Derivative
        derivative = (error - self.previous_error) / self.dt
        d_term = self.kd * derivative
        
        # Total output
        output = p_term + i_term + d_term
        
        # Apply limits
        output = np.clip(output, self.limits[0], self.limits[1])
        
        # Anti-windup
        if output in self.limits:
            self.integral -= error * self.dt
        
        self.previous_error = error
        return output

class FlightController:
    """Complete flight control system for fixed-wing UAV"""
    
    def __init__(self, dt=0.01):
        self.dt = dt
        
        # Pitch controller (altitude hold)
        self.pitch_pid = PIDController(2.0, 0.1, 0.5, dt, (-0.3, 0.3))
        
        # Roll controller (bank angle)
        self.roll_pid = PIDController(1.5, 0.0, 0.3, dt, (-0.4, 0.4))
        
        # Airspeed controller
        self.airspeed_pid = PIDController(0.5, 0.05, 0.1, dt, (0.0, 1.0))
        
        # Altitude setpoint
        self.altitude_setpoint = 100.0
        self.airspeed_setpoint = 25.0
        
    def update(self, t, state):
        """Compute control inputs"""
        # Extract state
        u, v, w = state[0:3]
        phi, theta, psi = state[6:9]
        altitude = -state[11]  # Convert to altitude above sea level
        
        V = np.sqrt(u**2 + v**2 + w**2)
        
        # Altitude hold via pitch control
        altitude_error = self.altitude_setpoint - altitude
        pitch_command = self.pitch_pid.update(0, altitude_error)
        
        # Simple wings-level command
        roll_command = self.roll_pid.update(0, phi)
        
        # Airspeed hold via throttle
        throttle = self.airspeed_pid.update(self.airspeed_setpoint, V)
        
        # Control vector: [elevator, aileron, rudder, throttle]
        controls = [
            pitch_command,    # elevator
            roll_command,     # aileron  
            0.0,             # rudder
            throttle         # throttle
        ]
        
        return controls
```

11. src/aeropy/visualization/plotter.py

```python
import matplotlib.pyplot as plt
import numpy as np

class FlightPlotter:
    """Visualization tools for flight data"""
    
    def __init__(self):
        self.fig = None
        self.axs = None
        
    def create_subplots(self, n_rows=3, n_cols=2, figsize=(12, 10)):
        self.fig, self.axs = plt.subplots(n_rows, n_cols, figsize=figsize)
        return self.fig, self.axs
    
    def plot_trajectory(self, time, states, title="Flight Trajectory"):
        """Plot comprehensive flight data"""
        if self.axs is None:
            self.create_subplots()
        
        # Extract states
        u, v, w = states[0:3, :]
        phi, theta, psi = states[6:9, :] * 180/np.pi  # Convert to degrees
        x, y, z = states[9:12, :]
        altitude = -z
        
        # Airspeed
        V = np.sqrt(u**2 + v**2 + w**2)
        
        # Plot 1: Trajectory
        self.axs[0,0].plot(x, y)
        self.axs[0,0].set_xlabel('East Position (m)')
        self.axs[0,0].set_ylabel('North Position (m)')
        self.axs[0,0].set_title('Horizontal Trajectory')
        self.axs[0,0].grid(True)
        
        # Plot 2: Altitude
        self.axs[0,1].plot(time, altitude)
        self.axs[0,1].set_xlabel('Time (s)')
        self.axs[0,1].set_ylabel('Altitude (m)')
        self.axs[0,1].set_title('Altitude')
        self.axs[0,1].grid(True)
        
        # Plot 3: Airspeed
        self.axs[1,0].plot(time, V)
        self.axs[1,0].set_xlabel('Time (s)')
        self.axs[1,0].set_ylabel('Airspeed (m/s)')
        self.axs[1,0].set_title('Airspeed')
        self.axs[1,0].grid(True)
        
        # Plot 4: Euler angles
        self.axs[1,1].plot(time, phi, label='Roll')
        self.axs[1,1].plot(time, theta, label='Pitch')
        self.axs[1,1].plot(time, psi, label='Yaw')
        self.axs[1,1].set_xlabel('Time (s)')
        self.axs[1,1].set_ylabel('Angle (deg)')
        self.axs[1,1].set_title('Euler Angles')
        self.axs[1,1].legend()
        self.axs[1,1].grid(True)
        
        # Plot 5: Body velocities
        self.axs[2,0].plot(time, u, label='u')
        self.axs[2,0].plot(time, v, label='v')
        self.axs[2,0].plot(time, w, label='w')
        self.axs[2,0].set_xlabel('Time (s)')
        self.axs[2,0].set_ylabel('Velocity (m/s)')
        self.axs[2,0].set_title('Body Axes Velocities')
        self.axs[2,0].legend()
        self.axs[2,0].grid(True)
        
        # Plot 6: 3D trajectory
        ax_3d = self.fig.add_subplot(2, 3, 6, projection='3d')
        ax_3d.plot(x, y, altitude)
        ax_3d.set_xlabel('East (m)')
        ax_3d.set_ylabel('North (m)')
        ax_3d.set_zlabel('Altitude (m)')
        ax_3d.set_title('3D Trajectory')
        
        plt.tight_layout()
        return self.fig
```

12. examples/basic_simulation.py

```python
#!/usr/bin/env python3
"""
Basic UAV flight simulation example
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from aeropy.core.aircraft import FixedWingUAV
from aeropy.dynamics.eom import SixDOF
from aeropy.dynamics.controllers import FlightController
from aeropy.visualization.plotter import FlightPlotter

def main():
    print("AeroPy UAV Simulation")
    
    # Create UAV and simulator
    uav = FixedWingUAV()
    simulator = SixDOF(uav, dt=0.01)
    
    # Initial state: [u, v, w, p, q, r, phi, theta, psi, x, y, z]
    # Starting at 100m altitude, 25 m/s airspeed, level flight
    initial_state = np.array([
        25.0, 0.0, 0.0,        # u, v, w (body velocities)
        0.0, 0.0, 0.0,         # p, q, r (body rates)
        0.0, 0.0, 0.0,         # phi, theta, psi (Euler angles)
        0.0, 0.0, -100.0       # x, y, z (NED position)
    ])
    
    # Create flight controller
    controller = FlightController(dt=simulator.dt)
    
    def controls_func(t, state):
        return controller.update(t, state)
    
    # Run simulation
    print("Running simulation...")
    time, states = simulator.simulate(
        initial_state=initial_state,
        controls_func=controls_func,
        duration=60  # 60 seconds
    )
    
    # Plot results
    plotter = FlightPlotter()
    fig = plotter.plot_trajectory(time, states)
    
    # Save plot
    fig.savefig('flight_simulation.png', dpi=300, bbox_inches='tight')
    print("Simulation complete! Results saved to 'flight_simulation.png'")
    
    # Print final state
    final_altitude = -states[11, -1]
    final_airspeed = np.sqrt(states[0, -1]**2 + states[1, -1]**2 + states[2, -1]**2)
    print(f"Final altitude: {final_altitude:.1f} m")
    print(f"Final airspeed: {final_airspeed:.1f} m/s")

if __name__ == "__main__":
    main()
```

13. tests/test_aircraft.py

```python
import unittest
import numpy as np
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from aeropy.core.aircraft import FixedWingUAV, Quadcopter
from aeropy.core.atmosphere import StandardAtmosphere

class TestAircraft(unittest.TestCase):
    
    def test_fixed_wing_creation(self):
        uav = FixedWingUAV()
        self.assertEqual(uav.mass, 2.0)
        self.assertEqual(uav.wing_area, 0.6)
        
    def test_aerodynamic_coefficients(self):
        uav = FixedWingUAV()
        CL, CD, Cm = uav.aerodynamic_coefficients(0.1, 0.0)
        self.assertAlmostEqual(CL, 0.3 + 5.0 * 0.1)
        
    def test_quadcopter_thrust(self):
        quad = Quadcopter()
        max_thrust = quad.max_total_thrust()
        self.assertEqual(max_thrust, 32.0)

class TestAtmosphere(unittest.TestCase):
    
    def tes
