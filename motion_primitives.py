"""
Motion Primitives Module
Implements the core trajectory generation functions from the paper
"Fast and In Sync: Periodic Swarm Patterns for Quadrotors"
"""

import numpy as np
from typing import Callable, List, Tuple


class MotionPrimitive:
    """
    Base class for motion primitives as defined in Equation (1)
    MP_N = {t0, tf, {r_n}^N_n=1, T_d(r,t)}
    """
    
    def __init__(self, t0: float, tf: float, characteristic_vectors: np.ndarray):
        """
        Initialize a motion primitive
        
        Parameters:
        -----------
        t0 : float
            Start time
        tf : float
            End time
        characteristic_vectors : np.ndarray
            Array of shape (N, 3) containing characteristic vectors for N drones
        """
        self.t0 = t0
        self.tf = tf
        self.characteristic_vectors = characteristic_vectors
        self.N = len(characteristic_vectors)
    
    def trajectory(self, r: np.ndarray, t: float) -> np.ndarray:
        """
        Compute trajectory T_d(r, t) for a given characteristic vector and time
        Must be implemented by subclasses
        
        Parameters:
        -----------
        r : np.ndarray
            Characteristic vector (3D)
        t : float
            Time
            
        Returns:
        --------
        position : np.ndarray
            3D position at time t
        """
        raise NotImplementedError("Subclass must implement trajectory method")
    
    def get_drone_trajectory(self, drone_idx: int, t: float) -> np.ndarray:
        """
        Get trajectory for specific drone at time t
        
        Parameters:
        -----------
        drone_idx : int
            Index of the drone
        t : float
            Time
            
        Returns:
        --------
        position : np.ndarray
            3D position of drone at time t
        """
        return self.trajectory(self.characteristic_vectors[drone_idx], t)
    
    def get_all_trajectories(self, time_array: np.ndarray) -> np.ndarray:
        """
        Get trajectories for all drones over a time array
        
        Parameters:
        -----------
        time_array : np.ndarray
            Array of time points
            
        Returns:
        --------
        trajectories : np.ndarray
            Array of shape (N, len(time_array), 3) containing positions
        """
        trajectories = np.zeros((self.N, len(time_array), 3))
        for i in range(self.N):
            for t_idx, t in enumerate(time_array):
                trajectories[i, t_idx] = self.get_drone_trajectory(i, t)
        return trajectories


class PeriodicMotionPrimitive(MotionPrimitive):
    """
    Implements periodic motion primitives using Equation (2):
    T_d(r,t) = C(r) + sum_m [A_m(r)*sin(ω_m*t) + B_m(r)*cos(ω_m*t)]
    """
    
    def __init__(self, t0: float, tf: float, characteristic_vectors: np.ndarray,
                 C_func: Callable, A_funcs: List[Callable], B_funcs: List[Callable],
                 frequencies: List[float]):
        """
        Initialize a periodic motion primitive
        
        Parameters:
        -----------
        t0, tf : float
            Start and end times
        characteristic_vectors : np.ndarray
            Characteristic vectors for each drone
        C_func : Callable
            Function C(r) that returns center position (3D)
        A_funcs : List[Callable]
            List of functions A_m(r) for sine components
        B_funcs : List[Callable]
            List of functions B_m(r) for cosine components
        frequencies : List[float]
            List of angular frequencies ω_m
        """
        super().__init__(t0, tf, characteristic_vectors)
        self.C_func = C_func
        self.A_funcs = A_funcs
        self.B_funcs = B_funcs
        self.frequencies = frequencies
        self.M = len(frequencies)
        
        assert len(A_funcs) == self.M, "Number of A functions must match frequencies"
        assert len(B_funcs) == self.M, "Number of B functions must match frequencies"
    
    def trajectory(self, r: np.ndarray, t: float) -> np.ndarray:
        """
        Compute trajectory using Equation (2)
        """
        # Center position
        position = self.C_func(r)
        
        # Add periodic components
        for m in range(self.M):
            A_m = self.A_funcs[m](r)
            B_m = self.B_funcs[m](r)
            omega_m = self.frequencies[m]
            
            position += A_m * np.sin(omega_m * t)
            position += B_m * np.cos(omega_m * t)
        
        return position


class WaveMotionPrimitive(PeriodicMotionPrimitive):
    """
    Implements wave motion patterns based on Equation (4)
    Models elastic surface waves
    """
    
    def __init__(self, t0: float, tf: float, characteristic_vectors: np.ndarray,
                 a: float, b: float, h: float, c: float,
                 mode_pairs: List[Tuple[int, int]], amplitudes: List[Tuple[np.ndarray, np.ndarray]]):
        """
        Initialize wave motion primitive
        
        Parameters:
        -----------
        t0, tf : float
            Start and end times
        characteristic_vectors : np.ndarray
            Positions on the surface [0,a] x [0,b] x {h}
        a, b : float
            Dimensions of rectangular surface
        h : float
            Height of surface
        c : float
            Wave propagation speed
        mode_pairs : List[Tuple[int, int]]
            List of (μ1, μ2) mode pairs
        amplitudes : List[Tuple[np.ndarray, np.ndarray]]
            List of (a_μ1μ2, b_μ1μ2) amplitude vectors
        """
        self.a = a
        self.b = b
        self.h = h
        self.c = c
        self.mode_pairs = mode_pairs
        self.amplitudes = amplitudes
        
        # Compute frequencies using dispersion relation
        # ω²_μ1μ2 = c²π²(μ1²/a² + μ2²/b²)
        frequencies = []
        for mu1, mu2 in mode_pairs:
            omega_sq = (c * np.pi)**2 * (mu1**2 / a**2 + mu2**2 / b**2)
            frequencies.append(np.sqrt(omega_sq))
        
        # Define parameter functions
        C_func = lambda r: r  # Center is the characteristic vector itself
        
        A_funcs = []
        B_funcs = []
        for idx, (mu1, mu2) in enumerate(mode_pairs):
            a_mu, b_mu = amplitudes[idx]
            
            # A_m(r) = a_μ1μ2 * sin(μ1π*r1/a) * sin(μ2π*r2/b)
            A_funcs.append(
                lambda r, mu1=mu1, mu2=mu2, a_mu=a_mu: 
                    a_mu * np.sin(mu1 * np.pi * r[0] / a) * np.sin(mu2 * np.pi * r[1] / b)
            )
            
            # B_m(r) = b_μ1μ2 * sin(μ1π*r1/a) * sin(μ2π*r2/b)
            B_funcs.append(
                lambda r, mu1=mu1, mu2=mu2, b_mu=b_mu:
                    b_mu * np.sin(mu1 * np.pi * r[0] / a) * np.sin(mu2 * np.pi * r[1] / b)
            )
        
        super().__init__(t0, tf, characteristic_vectors, C_func, A_funcs, B_funcs, frequencies)


class RigidBodyRotation(PeriodicMotionPrimitive):
    """
    Implements rigid body rotation based on Equation (6)
    T_d(r,t) = ρ_o + e3*r3 + (e2*r1 - e1*r2)*sin(ωz*t) + (e1*r1 + e2*r2)*cos(ωz*t)
    """
    
    def __init__(self, t0: float, tf: float, characteristic_vectors: np.ndarray,
                 rho_o: np.ndarray, R_IBo: np.ndarray, omega_z: float):
        """
        Initialize rigid body rotation
        
        Parameters:
        -----------
        t0, tf : float
            Start and end times
        characteristic_vectors : np.ndarray
            Points on the rigid body in body frame
        rho_o : np.ndarray
            Origin position of the body frame in inertial frame
        R_IBo : np.ndarray
            Rotation matrix from F_Bo to F_I (shape 3x3)
        omega_z : float
            Angular velocity around z-axis
        """
        self.rho_o = rho_o
        self.R_IBo = R_IBo
        self.omega_z = omega_z
        
        # Extract basis vectors from rotation matrix
        self.e1 = R_IBo[:, 0]
        self.e2 = R_IBo[:, 1]
        self.e3 = R_IBo[:, 2]
        
        # Define parameter functions based on Equation (6)
        C_func = lambda r: rho_o + self.e3 * r[2]
        A_funcs = [lambda r: (self.e2 * r[0] - self.e1 * r[1])]
        B_funcs = [lambda r: (self.e1 * r[0] + self.e2 * r[1])]
        frequencies = [omega_z]
        
        super().__init__(t0, tf, characteristic_vectors, C_func, A_funcs, B_funcs, frequencies)


def create_grid_characteristic_vectors(nx: int, ny: int, a: float, b: float, h: float) -> np.ndarray:
    """
    Create characteristic vectors in a grid pattern on a rectangular surface
    
    Parameters:
    -----------
    nx, ny : int
        Number of points in x and y directions
    a, b : float
        Dimensions of rectangle
    h : float
        Height
        
    Returns:
    --------
    vectors : np.ndarray
        Array of shape (nx*ny, 3)
    """
    x = np.linspace(0, a, nx)
    y = np.linspace(0, b, ny)
    X, Y = np.meshgrid(x, y)
    
    vectors = np.zeros((nx * ny, 3))
    vectors[:, 0] = X.flatten()
    vectors[:, 1] = Y.flatten()
    vectors[:, 2] = h
    
    return vectors


def create_helix_characteristic_vectors(n_points: int, radius: float, height: float, 
                                       n_turns: float) -> np.ndarray:
    """
    Create characteristic vectors in a helix pattern (useful for cone rotation)
    
    Parameters:
    -----------
    n_points : int
        Number of points
    radius : float
        Radius of helix
    height : float
        Total height
    n_turns : float
        Number of complete turns
        
    Returns:
    --------
    vectors : np.ndarray
        Array of shape (n_points, 3)
    """
    theta = np.linspace(0, 2 * np.pi * n_turns, n_points)
    z = np.linspace(0, height, n_points)
    
    # For a cone, radius decreases with height
    r = radius * (1 - z / height)
    
    vectors = np.zeros((n_points, 3))
    vectors[:, 0] = r * np.cos(theta)
    vectors[:, 1] = r * np.sin(theta)
    vectors[:, 2] = z
    
    return vectors