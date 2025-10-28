"""
Motion Synchronization Module
Implements phase and amplitude compensation for periodic motions
Based on Section IV of the paper
"""

import numpy as np
from scipy import signal
from typing import Tuple, Dict, List


class MotionSynchronizer:
    """
    Compensates for amplitude and phase errors in periodic motion tracking
    """
    
    def __init__(self):
        """Initialize motion synchronizer"""
        self.frequency_response = {}  # Store H_i(jω) for different frequencies
        self.kappa = {}  # Amplitude scaling factors
        self.phi = {}  # Phase shift factors
    
    def simulate_closed_loop_response(self, frequencies: np.ndarray,
                                     damping_ratio: float = 0.7,
                                     natural_freq: float = 10.0,
                                     time_delay: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate the closed-loop transfer function response
        Models a typical quadrotor position control system
        
        Parameters:
        -----------
        frequencies : np.ndarray
            Array of frequencies to evaluate (rad/s)
        damping_ratio : float
            Damping ratio of second-order system
        natural_freq : float
            Natural frequency (rad/s)
        time_delay : float
            Communication and sensing delay (seconds)
            
        Returns:
        --------
        magnitude : np.ndarray
            |H(jω)| at each frequency
        phase : np.ndarray
            ∠H(jω) at each frequency (radians)
        """
        # Second-order system: H(s) = ωn² / (s² + 2ζωn*s + ωn²)
        # with time delay: e^(-τs)
        
        magnitude = np.zeros_like(frequencies)
        phase = np.zeros_like(frequencies)
        
        for i, omega in enumerate(frequencies):
            s = 1j * omega  # s = jω for frequency response
            
            # Second-order response
            H_second_order = natural_freq**2 / (s**2 + 2*damping_ratio*natural_freq*s + natural_freq**2)
            
            # Time delay response
            H_delay = np.exp(-time_delay * s)
            
            # Combined response
            H_total = H_second_order * H_delay
            
            magnitude[i] = np.abs(H_total)
            phase[i] = np.angle(H_total)
        
        return magnitude, phase
    
    def build_frequency_lookup_table(self, max_frequency: float = 10.0,
                                    n_points: int = 100,
                                    damping_ratio: float = 0.7,
                                    natural_freq: float = 10.0,
                                    time_delay: float = 0.05):
        """
        Build lookup table of frequency responses
        
        Parameters:
        -----------
        max_frequency : float
            Maximum frequency to model (rad/s)
        n_points : int
            Number of points in lookup table
        damping_ratio : float
            System damping ratio
        natural_freq : float
            System natural frequency (rad/s)
        time_delay : float
            System time delay (seconds)
        """
        frequencies = np.linspace(0.1, max_frequency, n_points)
        magnitude, phase = self.simulate_closed_loop_response(
            frequencies, damping_ratio, natural_freq, time_delay
        )
        
        for freq, mag, ph in zip(frequencies, magnitude, phase):
            self.frequency_response[freq] = (mag, ph)
    
    def get_compensation_factors(self, frequency: float) -> Tuple[float, float]:
        """
        Get amplitude scaling (κ) and phase shift (φ) for a given frequency
        Based on the formulas: κ = |H(jω)|^(-1), φ = -arg(H(jω))
        
        Parameters:
        -----------
        frequency : float
            Frequency to compensate (rad/s)
            
        Returns:
        --------
        kappa : float
            Amplitude scaling factor
        phi : float
            Phase shift (radians)
        """
        # Find nearest frequency in lookup table
        frequencies = np.array(list(self.frequency_response.keys()))
        idx = np.argmin(np.abs(frequencies - frequency))
        nearest_freq = frequencies[idx]
        
        magnitude, phase = self.frequency_response[nearest_freq]
        
        # Compute compensation factors
        kappa = 1.0 / (magnitude + 1e-6)  # Avoid division by zero
        phi = -phase
        
        return kappa, phi
    
    def compensate_trajectory(self, trajectory_func: callable,
                            frequencies: List[float],
                            A_funcs: List[callable],
                            B_funcs: List[callable],
                            C_func: callable,
                            r: np.ndarray,
                            time_array: np.ndarray) -> np.ndarray:
        """
        Apply compensation to a periodic trajectory
        Implements Equation (12):
        T_r,i(r,t) = C_i(r) + Σ κ_m,i * A_m,i(r) * sin(ω_m*t + φ_m,i) + ...
        
        Parameters:
        -----------
        trajectory_func : callable
            Original trajectory function
        frequencies : List[float]
            List of frequencies in the motion primitive
        A_funcs, B_funcs : List[callable]
            Amplitude functions
        C_func : callable
            Center function
        r : np.ndarray
            Characteristic vector
        time_array : np.ndarray
            Time points to evaluate
            
        Returns:
        --------
        compensated_trajectory : np.ndarray
            Compensated trajectory (len(time_array), 3)
        """
        compensated = np.zeros((len(time_array), 3))
        
        # Start with center
        C = C_func(r)
        
        for t_idx, t in enumerate(time_array):
            position = C.copy()
            
            # Add compensated periodic components
            for m, omega_m in enumerate(frequencies):
                # Get compensation factors
                kappa, phi = self.get_compensation_factors(omega_m)
                
                # Get amplitudes
                A_m = A_funcs[m](r)
                B_m = B_funcs[m](r)
                
                # Apply compensation (Equation 12)
                position += kappa * A_m * np.sin(omega_m * t + phi)
                position += kappa * B_m * np.cos(omega_m * t + phi)
            
            compensated[t_idx] = position
        
        return compensated
    
    def simulate_tracking_error(self, desired_traj: np.ndarray,
                               time_array: np.ndarray,
                               damping_ratio: float = 0.7,
                               natural_freq: float = 10.0,
                               time_delay: float = 0.05,
                               noise_std: float = 0.01) -> np.ndarray:
        """
        Simulate actual trajectory with system dynamics and delays
        
        Parameters:
        -----------
        desired_traj : np.ndarray
            Desired trajectory (n_samples, 3)
        time_array : np.ndarray
            Time array
        damping_ratio : float
            System damping
        natural_freq : float
            Natural frequency
        time_delay : float
            Time delay
        noise_std : float
            Measurement noise standard deviation
            
        Returns:
        --------
        actual_traj : np.ndarray
            Simulated actual trajectory with delays and errors
        """
        dt = time_array[1] - time_array[0]
        n_samples = len(time_array)
        actual_traj = np.zeros_like(desired_traj)
        
        # Create second-order system for each axis
        num = [natural_freq**2]
        den = [1, 2*damping_ratio*natural_freq, natural_freq**2]
        system = signal.TransferFunction(num, den)
        
        for dim in range(3):
            # Simulate system response
            _, response = signal.dlsim(
                signal.cont2discrete((num, den), dt),
                desired_traj[:, dim]
            )
            
            # Add time delay by shifting
            delay_samples = int(time_delay / dt)
            if delay_samples < n_samples:
                actual_traj[:, dim] = np.concatenate([
                    desired_traj[:delay_samples, dim],  # Initial delay
                    response[:-delay_samples, 0]  # Delayed response
                ])
            else:
                actual_traj[:, dim] = desired_traj[:, dim]  # No delay if too large
            
            # Add measurement noise
            actual_traj[:, dim] += np.random.normal(0, noise_std, n_samples)
        
        return actual_traj
    
    def compute_tracking_metrics(self, desired: np.ndarray, 
                                actual: np.ndarray) -> Dict[str, float]:
        """
        Compute tracking performance metrics
        
        Parameters:
        -----------
        desired : np.ndarray
            Desired trajectory
        actual : np.ndarray
            Actual trajectory
            
        Returns:
        --------
        metrics : dict
            Dictionary with RMSE, max error, mean error
        """
        error = desired - actual
        distance_error = np.linalg.norm(error, axis=1)
        
        return {
            'rmse': np.sqrt(np.mean(distance_error**2)),
            'max_error': np.max(distance_error),
            'mean_error': np.mean(distance_error),
            'std_error': np.std(distance_error)
        }