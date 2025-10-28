"""
Visualization Module
Creates comprehensive visualizations of drone swarm motion primitives and transitions
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
import matplotlib.patches as mpatches
from typing import List, Tuple, Optional


class SwarmVisualizer:
    """
    Comprehensive visualization tools for drone swarm choreography
    """
    
    def __init__(self, figsize: Tuple[int, int] = (15, 10)):
        """
        Initialize visualizer
        
        Parameters:
        -----------
        figsize : Tuple[int, int]
            Figure size for plots
        """
        self.figsize = figsize
        # Try to use seaborn style, fall back to default with grid if not available
        try:
            plt.style.use('seaborn-v0_8-darkgrid')
        except OSError:
            try:
                # Try alternative seaborn style names
                plt.style.use('seaborn-darkgrid')
            except OSError:
                try:
                    # Try seaborn-whitegrid as another alternative
                    plt.style.use('seaborn-whitegrid')
                except OSError:
                    # Fall back to default style with manual grid configuration
                    plt.style.use('default')
                    plt.rcParams['axes.grid'] = True
                    plt.rcParams['grid.alpha'] = 0.3
                    plt.rcParams['grid.color'] = 'gray'
    
    def plot_wave_amplitude_function(self, a: float, b: float, 
                                    mu1: int, mu2: int,
                                    amplitude: np.ndarray,
                                    save_path: Optional[str] = None):
        """
        Visualize wave amplitude function A_m(r) as shown in Figure 2b
        
        Parameters:
        -----------
        a, b : float
            Surface dimensions
        mu1, mu2 : int
            Wave mode numbers
        amplitude : np.ndarray
            3D amplitude vector
        save_path : Optional[str]
            Path to save figure
        """
        fig = plt.figure(figsize=self.figsize)
        
        # Create grid
        x = np.linspace(0, a, 50)
        y = np.linspace(0, b, 50)
        X, Y = np.meshgrid(x, y)
        
        # Compute amplitude function for each direction
        Z_x = amplitude[0] * np.sin(mu1 * np.pi * X / a) * np.sin(mu2 * np.pi * Y / b)
        Z_y = amplitude[1] * np.sin(mu1 * np.pi * X / a) * np.sin(mu2 * np.pi * Y / b)
        Z_z = amplitude[2] * np.sin(mu1 * np.pi * X / a) * np.sin(mu2 * np.pi * Y / b)
        
        # Plot each component
        for idx, (Z, label, color) in enumerate(zip(
            [Z_x, Z_y, Z_z], 
            ['X component', 'Y component', 'Z component'],
            ['red', 'green', 'blue']
        )):
            ax = fig.add_subplot(2, 2, idx+1, projection='3d')
            surf = ax.plot_surface(X, Y, Z, cmap=cm.coolwarm, alpha=0.8)
            ax.set_xlabel('x position')
            ax.set_ylabel('y position')
            ax.set_zlabel(f'Amplitude ({label})')
            ax.set_title(f'A_m(r) - {label}\nμ₁={mu1}, μ₂={mu2}')
            fig.colorbar(surf, ax=ax, shrink=0.5)
        
        # Plot magnitude
        ax = fig.add_subplot(2, 2, 4, projection='3d')
        Z_mag = np.sqrt(Z_x**2 + Z_y**2 + Z_z**2)
        surf = ax.plot_surface(X, Y, Z_mag, cmap=cm.viridis, alpha=0.8)
        ax.set_xlabel('x position')
        ax.set_ylabel('y position')
        ax.set_zlabel('Magnitude')
        ax.set_title(f'|A_m(r)| - Magnitude\nμ₁={mu1}, μ₂={mu2}')
        fig.colorbar(surf, ax=ax, shrink=0.5)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_wave_motion_snapshots(self, trajectories: np.ndarray,
                                   time_indices: List[int],
                                   time_array: np.ndarray,
                                   save_path: Optional[str] = None):
        """
        Plot snapshots of wave motion at different time points (Figure 2 style)
        
        Parameters:
        -----------
        trajectories : np.ndarray
            Drone trajectories (N, n_time, 3)
        time_indices : List[int]
            Indices of time points to visualize
        time_array : np.ndarray
            Time array
        save_path : Optional[str]
            Path to save figure
        """
        n_snapshots = len(time_indices)
        fig = plt.figure(figsize=(self.figsize[0], 5))
        
        for idx, t_idx in enumerate(time_indices):
            ax = fig.add_subplot(1, n_snapshots, idx+1, projection='3d')
            
            positions = trajectories[:, t_idx, :]
            
            # Plot drones as spheres
            ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2],
                      c=positions[:, 2], cmap='plasma', s=100, alpha=0.8,
                      edgecolors='black', linewidth=0.5)
            
            # Draw surface mesh
            if len(positions) > 4:
                from scipy.spatial import Delaunay
                points_2d = positions[:, :2]
                try:
                    tri = Delaunay(points_2d)
                    ax.plot_trisurf(positions[:, 0], positions[:, 1], positions[:, 2],
                                   triangles=tri.simplices, alpha=0.2, color='cyan')
                except:
                    pass  # Skip if triangulation fails
            
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            ax.set_zlabel('Z (m)')
            ax.set_title(f't = {time_array[t_idx]:.2f}s')
            
            # Equal aspect ratio
            max_range = np.array([
                positions[:, 0].max()-positions[:, 0].min(),
                positions[:, 1].max()-positions[:, 1].min(),
                positions[:, 2].max()-positions[:, 2].min()
            ]).max() / 2.0
            mid_x = (positions[:, 0].max()+positions[:, 0].min()) * 0.5
            mid_y = (positions[:, 1].max()+positions[:, 1].min()) * 0.5
            mid_z = (positions[:, 2].max()+positions[:, 2].min()) * 0.5
            ax.set_xlim(mid_x - max_range, mid_x + max_range)
            ax.set_ylim(mid_y - max_range, mid_y + max_range)
            ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_rigid_body_rotation(self, trajectories: np.ndarray,
                                time_array: np.ndarray,
                                characteristic_vectors: np.ndarray,
                                save_path: Optional[str] = None):
        """
        Visualize rigid body rotation pattern (Figure 3 style)
        
        Parameters:
        -----------
        trajectories : np.ndarray
            Drone trajectories (N, n_time, 3)
        time_array : np.ndarray
            Time array
        characteristic_vectors : np.ndarray
            Characteristic vectors defining the shape
        save_path : Optional[str]
            Path to save figure
        """
        fig = plt.figure(figsize=self.figsize)
        ax = fig.add_subplot(111, projection='3d')
        
        N = trajectories.shape[0]
        
        # Plot trajectories with color gradient
        for i in range(N):
            traj = trajectories[i]
            # Color by time
            colors = cm.jet(np.linspace(0, 1, len(time_array)))
            
            for j in range(len(time_array)-1):
                ax.plot(traj[j:j+2, 0], traj[j:j+2, 1], traj[j:j+2, 2],
                       color=colors[j], linewidth=2, alpha=0.7)
            
            # Mark start and end
            ax.scatter(traj[0, 0], traj[0, 1], traj[0, 2],
                      c='yellow', s=100, marker='o', edgecolors='black',
                      linewidth=2, label='Start' if i == 0 else '')
            ax.scatter(traj[-1, 0], traj[-1, 1], traj[-1, 2],
                      c='red', s=100, marker='s', edgecolors='black',
                      linewidth=2, label='End' if i == 0 else '')
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('Rigid Body Rotation Pattern\n(Color: Yellow→Red indicates time progression)')
        ax.legend()
        
        # Add colorbar for time
        sm = cm.ScalarMappable(cmap=cm.jet, 
                               norm=plt.Normalize(vmin=time_array[0], vmax=time_array[-1]))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, shrink=0.5, pad=0.1)
        cbar.set_label('Time (s)')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_transition_trajectories(self, trajectories: np.ndarray,
                                    transitions: np.ndarray,
                                    collision_info: Optional[List[Tuple[int, int]]] = None,
                                    save_path: Optional[str] = None):
        """
        Visualize transition trajectories (Figure 4 style)
        
        Parameters:
        -----------
        trajectories : np.ndarray
            Initial trajectories (N, n_time, 3)
        transitions : np.ndarray
            Transition trajectories (N, n_time, 3)
        collision_info : Optional[List[Tuple[int, int]]]
            List of (drone_i, drone_j) collision pairs
        save_path : Optional[str]
            Path to save figure
        """
        fig = plt.figure(figsize=self.figsize)
        
        # Top view
        ax1 = fig.add_subplot(121)
        ax1.set_title('Top View (X-Y plane)')
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.grid(True, alpha=0.3)
        ax1.set_aspect('equal')
        
        # Front view
        ax2 = fig.add_subplot(122)
        ax2.set_title('Front View (X-Z plane)')
        ax2.set_xlabel('X (m)')
        ax2.set_ylabel('Z (m)')
        ax2.grid(True, alpha=0.3)
        ax2.set_aspect('equal')
        
        N = transitions.shape[0]
        
        for i in range(N):
            # Determine if this drone has collision
            has_collision = False
            if collision_info:
                has_collision = any(i in pair for pair in collision_info)
            
            color = 'blue' if not has_collision else 'red'
            alpha = 0.8 if not has_collision else 0.9
            linewidth = 1.5 if not has_collision else 2.5
            
            # Plot transitions
            ax1.plot(transitions[i, :, 0], transitions[i, :, 1], 
                    color=color, alpha=alpha, linewidth=linewidth)
            ax2.plot(transitions[i, :, 0], transitions[i, :, 2],
                    color=color, alpha=alpha, linewidth=linewidth)
            
            # Mark start and end
            ax1.scatter(transitions[i, 0, 0], transitions[i, 0, 1],
                       c='yellow', s=80, marker='o', edgecolors='black', zorder=5)
            ax1.scatter(transitions[i, -1, 0], transitions[i, -1, 1],
                       c='green', s=80, marker='s', edgecolors='black', zorder=5)
            
            ax2.scatter(transitions[i, 0, 0], transitions[i, 0, 2],
                       c='yellow', s=80, marker='o', edgecolors='black', zorder=5)
            ax2.scatter(transitions[i, -1, 0], transitions[i, -1, 2],
                       c='green', s=80, marker='s', edgecolors='black', zorder=5)
        
        # Legend
        legend_elements = [
            mpatches.Patch(color='blue', label='Collision-free trajectory'),
            mpatches.Patch(color='red', label='Collision trajectory (before adjustment)'),
            mpatches.Patch(color='yellow', label='Start position'),
            mpatches.Patch(color='green', label='End position')
        ]
        ax1.legend(handles=legend_elements, loc='upper right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_frequency_response(self, frequencies: np.ndarray,
                               magnitude: np.ndarray,
                               phase: np.ndarray,
                               save_path: Optional[str] = None):
        """
        Plot Bode plot (magnitude and phase) - Figure 5 style
        
        Parameters:
        -----------
        frequencies : np.ndarray
            Frequency array (rad/s)
        magnitude : np.ndarray
            Magnitude response |H(jω)|
        phase : np.ndarray
            Phase response ∠H(jω) (radians)
        save_path : Optional[str]
            Path to save figure
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(self.figsize[0], 8))
        
        # Magnitude plot
        ax1.semilogx(frequencies, 20*np.log10(magnitude), 'b-', linewidth=2)
        ax1.grid(True, which='both', alpha=0.3)
        ax1.set_ylabel('Magnitude (dB)')
        ax1.set_title('Frequency Response (Bode Plot)')
        ax1.axhline(y=0, color='r', linestyle='--', alpha=0.5, label='0 dB')
        ax1.legend()
        
        # Phase plot
        phase_deg = np.degrees(phase)
        ax2.semilogx(frequencies, phase_deg, 'r-', linewidth=2)
        ax2.grid(True, which='both', alpha=0.3)
        ax2.set_xlabel('Frequency (rad/s)')
        ax2.set_ylabel('Phase (degrees)')
        ax2.axhline(y=0, color='b', linestyle='--', alpha=0.5, label='0°')
        ax2.axhline(y=-180, color='g', linestyle='--', alpha=0.5, label='-180°')
        ax2.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_tracking_performance(self, time_array: np.ndarray,
                                 desired: np.ndarray,
                                 actual_uncompensated: np.ndarray,
                                 actual_compensated: np.ndarray,
                                 drone_idx: int = 0,
                                 save_path: Optional[str] = None):
        """
        Plot tracking performance with and without compensation - Figure 6 style
        
        Parameters:
        -----------
        time_array : np.ndarray
            Time array
        desired : np.ndarray
            Desired trajectory (n_time, 3)
        actual_uncomp: np.ndarray
            Actual trajectory without compensation (n_time, 3)
        actual_compensated : np.ndarray
            Actual trajectory with compensation (n_time, 3)
        drone_idx : int
            Index of drone to plot
        save_path : Optional[str]
            Path to save figure
        """
        fig, axes = plt.subplots(2, 1, figsize=(self.figsize[0], 8))
        
        # Position tracking in one dimension (e.g., z)
        ax1 = axes[0]
        ax1.plot(time_array, desired[:, 2], 'y-', linewidth=2, label='Desired', alpha=0.8)
        ax1.plot(time_array, actual_uncompensated[:, 2], 'r--', linewidth=1.5, 
                label='Actual (no compensation)', alpha=0.7)
        ax1.plot(time_array, actual_compensated[:, 2], 'b-', linewidth=1.5,
                label='Actual (with compensation)', alpha=0.7)
        ax1.set_ylabel('Z Position (m)')
        ax1.set_title('Motion Synchronization Performance')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Tracking error
        ax2 = axes[1]
        error_uncomp = np.linalg.norm(desired - actual_uncompensated, axis=1)
        error_comp = np.linalg.norm(desired - actual_compensated, axis=1)
        
        ax2.plot(time_array, error_uncomp, 'r-', linewidth=2, 
                label='Error without compensation', alpha=0.7)
        ax2.plot(time_array, error_comp, 'b-', linewidth=2,
                label='Error with compensation', alpha=0.7)
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Tracking Error (m)')
        ax2.set_title('Position Tracking Error')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Add statistics
        mean_error_uncomp = np.mean(error_uncomp)
        mean_error_comp = np.mean(error_comp)
        improvement = (1 - mean_error_comp/mean_error_uncomp) * 100
        
        textstr = f'Mean Error (no comp): {mean_error_uncomp:.4f}m\n'
        textstr += f'Mean Error (with comp): {mean_error_comp:.4f}m\n'
        textstr += f'Improvement: {improvement:.1f}%'
        ax2.text(0.02, 0.98, textstr, transform=ax2.transAxes, fontsize=10,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_3d_animation(self, trajectories: np.ndarray,
                           time_array: np.ndarray,
                           save_path: Optional[str] = None,
                           interval: int = 50):
        """
        Create 3D animation of drone swarm motion
        
        Parameters:
        -----------
        trajectories : np.ndarray
            Drone trajectories (N, n_time, 3)
        time_array : np.ndarray
            Time array
        save_path : Optional[str]
            Path to save animation (as .gif or .mp4)
        interval : int
            Time between frames in milliseconds
        """
        fig = plt.figure(figsize=self.figsize)
        ax = fig.add_subplot(111, projection='3d')
        
        N = trajectories.shape[0]
        n_time = trajectories.shape[1]
        
        # Initialize plot elements
        scatter = ax.scatter([], [], [], s=100, c='blue', alpha=0.8, edgecolors='black')
        trails = [ax.plot([], [], [], 'b-', alpha=0.3, linewidth=1)[0] for _ in range(N)]
        time_text = ax.text2D(0.05, 0.95, '', transform=ax.transAxes)
        
        # Set fixed limits
        all_pos = trajectories.reshape(-1, 3)
        ax.set_xlim([all_pos[:, 0].min()-0.5, all_pos[:, 0].max()+0.5])
        ax.set_ylim([all_pos[:, 1].min()-0.5, all_pos[:, 1].max()+0.5])
        ax.set_zlim([all_pos[:, 2].min()-0.5, all_pos[:, 2].max()+0.5])
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('Drone Swarm Animation')
        
        def update(frame):
            # Update drone positions
            positions = trajectories[:, frame, :]
            scatter._offsets3d = (positions[:, 0], positions[:, 1], positions[:, 2])
            
            # Update trails (show last 20 frames)
            trail_length = min(20, frame)
            for i in range(N):
                start_idx = max(0, frame - trail_length)
                trail_data = trajectories[i, start_idx:frame+1, :]
                trails[i].set_data(trail_data[:, 0], trail_data[:, 1])
                trails[i].set_3d_properties(trail_data[:, 2])
            
            # Update time text
            time_text.set_text(f'Time: {time_array[frame]:.2f}s')
            
            return [scatter] + trails + [time_text]
        
        anim = FuncAnimation(fig, update, frames=n_time, interval=interval, blit=False)
        
        if save_path:
            anim.save(save_path, writer='pillow', fps=1000//interval)
            print(f"Animation saved to {save_path}")
        
        plt.show()
        return anim