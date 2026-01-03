"""
Three-Body Problem Visualization
Demonstrates chaos through sensitive dependence on initial conditions.

Run with: python three_body.py

Controls:
    SPACE  - Pause/Resume
    R      - Reset current scenario
    1-5    - Switch scenarios
    +/=    - Speed up
    -      - Slow down
    T      - Toggle trails
    D      - Toggle divergence comparison view
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.gridspec as gridspec


# =============================================================================
# Physics Engine
# =============================================================================

class ThreeBodySimulation:
    """Simulates gravitational dynamics of three bodies using RK4 integration."""

    G = 1.0  # Gravitational constant (normalized units)

    def __init__(self, masses, positions, velocities, softening=0.05):
        """
        Initialize simulation.

        Args:
            masses: Array of 3 masses
            positions: Array of shape (3, 2) for x,y positions
            velocities: Array of shape (3, 2) for vx,vy velocities
            softening: Small value to prevent singularity at collision
        """
        self.masses = np.array(masses, dtype=float)
        self.positions = np.array(positions, dtype=float)
        self.velocities = np.array(velocities, dtype=float)
        self.softening = softening
        self.time = 0.0

        # Store initial conditions for reset
        self.initial_positions = self.positions.copy()
        self.initial_velocities = self.velocities.copy()

        # Trail history
        self.trail_length = 500
        self.trail_history = [[] for _ in range(3)]

    def reset(self):
        """Reset to initial conditions."""
        self.positions = self.initial_positions.copy()
        self.velocities = self.initial_velocities.copy()
        self.time = 0.0
        self.trail_history = [[] for _ in range(3)]

    def compute_accelerations(self, positions):
        """Compute gravitational accelerations for all bodies."""
        accelerations = np.zeros_like(positions)

        for i in range(3):
            for j in range(3):
                if i != j:
                    r_vec = positions[j] - positions[i]
                    r_mag = np.sqrt(np.sum(r_vec**2) + self.softening**2)
                    accelerations[i] += self.G * self.masses[j] * r_vec / r_mag**3

        return accelerations

    def step(self, dt):
        """Advance simulation by dt using RK4 integration."""
        # RK4 for coupled position-velocity system
        pos, vel = self.positions, self.velocities

        # k1
        a1 = self.compute_accelerations(pos)
        k1_pos = vel
        k1_vel = a1

        # k2
        pos2 = pos + 0.5 * dt * k1_pos
        vel2 = vel + 0.5 * dt * k1_vel
        a2 = self.compute_accelerations(pos2)
        k2_pos = vel2
        k2_vel = a2

        # k3
        pos3 = pos + 0.5 * dt * k2_pos
        vel3 = vel + 0.5 * dt * k2_vel
        a3 = self.compute_accelerations(pos3)
        k3_pos = vel3
        k3_vel = a3

        # k4
        pos4 = pos + dt * k3_pos
        vel4 = vel + dt * k3_vel
        a4 = self.compute_accelerations(pos4)
        k4_pos = vel4
        k4_vel = a4

        # Update
        self.positions = pos + (dt / 6) * (k1_pos + 2*k2_pos + 2*k3_pos + k4_pos)
        self.velocities = vel + (dt / 6) * (k1_vel + 2*k2_vel + 2*k3_vel + k4_vel)
        self.time += dt

        # Record trail
        for i in range(3):
            self.trail_history[i].append(self.positions[i].copy())
            if len(self.trail_history[i]) > self.trail_length:
                self.trail_history[i].pop(0)

    def get_energy(self):
        """Calculate total energy (kinetic + potential) for validation."""
        # Kinetic energy
        KE = 0.5 * np.sum(self.masses[:, np.newaxis] * self.velocities**2)

        # Potential energy
        PE = 0
        for i in range(3):
            for j in range(i + 1, 3):
                r = np.linalg.norm(self.positions[j] - self.positions[i])
                PE -= self.G * self.masses[i] * self.masses[j] / r

        return KE + PE

    def get_center_of_mass(self):
        """Calculate center of mass position."""
        total_mass = np.sum(self.masses)
        return np.sum(self.masses[:, np.newaxis] * self.positions, axis=0) / total_mass


# =============================================================================
# Scenario Presets
# =============================================================================

def make_scenario(name):
    """Create initial conditions for various famous three-body configurations."""

    if name == "chaos":
        # Random-ish chaotic setup - three equal masses
        masses = [1.0, 1.0, 1.0]
        positions = [
            [-1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.5]
        ]
        velocities = [
            [0.3, 0.3],
            [-0.3, -0.1],
            [0.0, -0.2]
        ]
        description = "Chaos Demo: Three equal masses"

    elif name == "figure8":
        # Famous figure-8 periodic orbit (Chenciner & Montgomery, 2000)
        # These are the exact initial conditions for the stable figure-8
        masses = [1.0, 1.0, 1.0]
        positions = [
            [-0.97000436, 0.24308753],
            [0.97000436, -0.24308753],
            [0.0, 0.0]
        ]
        # Velocities derived from the periodic solution
        v3 = [0.93240737, 0.86473146]
        velocities = [
            [v3[0] / 2, v3[1] / 2],
            [v3[0] / 2, v3[1] / 2],
            [-v3[0], -v3[1]]
        ]
        description = "Figure-8 Orbit: Stable periodic solution"

    elif name == "pythagorean":
        # Pythagorean three-body problem (Szebehely & Peters, 1967)
        # Masses 3, 4, 5 at vertices of a 3-4-5 right triangle
        masses = [3.0, 4.0, 5.0]
        positions = [
            [1.0, 3.0],
            [-2.0, -1.0],
            [1.0, -1.0]
        ]
        velocities = [
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0]
        ]
        description = "Pythagorean: Masses 3,4,5 - classic chaos"

    elif name == "lagrange":
        # Lagrange equilateral triangle solution
        # Three equal masses at vertices of equilateral triangle, rotating
        masses = [1.0, 1.0, 1.0]
        r = 1.0  # Distance from center
        omega = np.sqrt(3 * 1.0 / r**3)  # Angular velocity for circular orbit

        angles = [0, 2*np.pi/3, 4*np.pi/3]
        positions = [[r * np.cos(a), r * np.sin(a)] for a in angles]
        velocities = [[-r * omega * np.sin(a), r * omega * np.cos(a)] for a in angles]
        description = "Lagrange: Equilateral triangle orbit"

    elif name == "hierarchical":
        # Sun-Planet-Moon type: one large mass with a smaller orbiting pair
        masses = [10.0, 1.0, 0.1]
        positions = [
            [0.0, 0.0],
            [5.0, 0.0],
            [5.3, 0.0]
        ]
        # Circular orbit velocities
        v_planet = np.sqrt(10.0 / 5.0)
        v_moon_rel = np.sqrt(1.0 / 0.3)
        velocities = [
            [0.0, 0.0],
            [0.0, v_planet],
            [0.0, v_planet + v_moon_rel]
        ]
        description = "Hierarchical: Sun-Planet-Moon system"

    else:
        raise ValueError(f"Unknown scenario: {name}")

    return masses, positions, velocities, description


def perturb_positions(positions, epsilon=1e-5):
    """Add tiny perturbation to positions for chaos demonstration."""
    return [[p[0] * (1 + epsilon), p[1] * (1 + epsilon)] for p in positions]


# =============================================================================
# Visualization
# =============================================================================

class ThreeBodyVisualizer:
    """Interactive visualization of the three-body problem."""

    COLORS = ['#FF6B6B', '#4ECDC4', '#45B7D1']  # Red, Teal, Blue
    SCENARIOS = ['chaos', 'figure8', 'pythagorean', 'lagrange', 'hierarchical']

    def __init__(self):
        self.current_scenario = 0
        self.paused = False
        self.show_trails = True
        self.show_divergence = True
        self.speed_multiplier = 1.0
        self.dt = 0.002  # Smaller timestep for better energy conservation

        # Create simulations
        self.setup_simulations()

        # Divergence tracking
        self.divergence_history = []
        self.time_history = []

        # Setup figure
        self.setup_figure()

    def setup_simulations(self):
        """Initialize both original and perturbed simulations."""
        scenario = self.SCENARIOS[self.current_scenario]
        masses, positions, velocities, self.description = make_scenario(scenario)

        # Original simulation
        self.sim1 = ThreeBodySimulation(masses, positions, velocities)

        # Perturbed simulation (tiny difference in initial positions)
        perturbed_positions = perturb_positions(positions, epsilon=1e-5)
        self.sim2 = ThreeBodySimulation(masses, perturbed_positions, velocities)

        # Reset divergence tracking
        self.divergence_history = []
        self.time_history = []

    def setup_figure(self):
        """Create the matplotlib figure and axes."""
        self.fig = plt.figure(figsize=(14, 10))
        self.fig.patch.set_facecolor('#1a1a2e')

        # Create grid layout
        gs = gridspec.GridSpec(3, 2, height_ratios=[3, 1, 0.3],
                               hspace=0.25, wspace=0.15)

        # Main simulation panels
        self.ax1 = self.fig.add_subplot(gs[0, 0])
        self.ax2 = self.fig.add_subplot(gs[0, 1])

        # Divergence plot
        self.ax_div = self.fig.add_subplot(gs[1, :])

        # Controls text area
        self.ax_ctrl = self.fig.add_subplot(gs[2, :])
        self.ax_ctrl.axis('off')

        # Style axes
        for ax in [self.ax1, self.ax2]:
            ax.set_facecolor('#16213e')
            ax.set_aspect('equal')
            ax.tick_params(colors='white')
            for spine in ax.spines.values():
                spine.set_color('#4a4e69')

        self.ax_div.set_facecolor('#16213e')
        self.ax_div.tick_params(colors='white')
        for spine in self.ax_div.spines.values():
            spine.set_color('#4a4e69')

        # Labels
        self.ax1.set_title('Original System', color='white', fontsize=12, fontweight='bold')
        self.ax2.set_title('Perturbed System (+0.001%)', color='white', fontsize=12, fontweight='bold')
        self.ax_div.set_xlabel('Time', color='white')
        self.ax_div.set_ylabel('Divergence (log scale)', color='white')
        self.ax_div.set_title('Trajectory Divergence Over Time', color='white', fontsize=10)

        # Main title
        self.title = self.fig.suptitle(
            f'Three-Body Problem: {self.description}',
            color='white', fontsize=14, fontweight='bold', y=0.98
        )

        # Controls text
        controls_text = (
            'SPACE: Pause/Resume | R: Reset | 1-5: Scenarios | +/-: Speed | T: Trails | D: Divergence view'
        )
        self.ax_ctrl.text(0.5, 0.5, controls_text, transform=self.ax_ctrl.transAxes,
                         ha='center', va='center', color='#888888', fontsize=9,
                         family='monospace')

        # Create artists for animation
        self.create_artists()

        # Connect keyboard events
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)

    def create_artists(self):
        """Create matplotlib artists for bodies and trails."""
        # Body circles
        self.bodies1 = []
        self.bodies2 = []

        for i in range(3):
            size = 150 * np.sqrt(self.sim1.masses[i])
            b1 = self.ax1.scatter([], [], s=size, c=self.COLORS[i],
                                  edgecolors='white', linewidths=1.5, zorder=5)
            b2 = self.ax2.scatter([], [], s=size, c=self.COLORS[i],
                                  edgecolors='white', linewidths=1.5, zorder=5)
            self.bodies1.append(b1)
            self.bodies2.append(b2)

        # Trail lines
        self.trails1 = []
        self.trails2 = []
        for i in range(3):
            t1, = self.ax1.plot([], [], color=self.COLORS[i], alpha=0.5, linewidth=1)
            t2, = self.ax2.plot([], [], color=self.COLORS[i], alpha=0.5, linewidth=1)
            self.trails1.append(t1)
            self.trails2.append(t2)

        # Center of mass markers
        self.com1 = self.ax1.scatter([], [], s=50, c='white', marker='+', linewidths=2, zorder=4)
        self.com2 = self.ax2.scatter([], [], s=50, c='white', marker='+', linewidths=2, zorder=4)

        # Divergence line
        self.div_line, = self.ax_div.plot([], [], color='#f72585', linewidth=2)

        # Info text
        self.info_text1 = self.ax1.text(0.02, 0.98, '', transform=self.ax1.transAxes,
                                        color='white', fontsize=9, va='top',
                                        family='monospace')
        self.info_text2 = self.ax2.text(0.02, 0.98, '', transform=self.ax2.transAxes,
                                        color='white', fontsize=9, va='top',
                                        family='monospace')

    def on_key_press(self, event):
        """Handle keyboard input."""
        if event.key == ' ':
            self.paused = not self.paused
        elif event.key == 'r':
            self.reset()
        elif event.key in '12345':
            self.current_scenario = int(event.key) - 1
            self.reset()
        elif event.key in ['+', '=']:
            self.speed_multiplier = min(5.0, self.speed_multiplier * 1.5)
        elif event.key == '-':
            self.speed_multiplier = max(0.1, self.speed_multiplier / 1.5)
        elif event.key == 't':
            self.show_trails = not self.show_trails
        elif event.key == 'd':
            self.show_divergence = not self.show_divergence
            self.ax2.set_visible(self.show_divergence)
            self.ax_div.set_visible(self.show_divergence)
            if not self.show_divergence:
                self.ax1.set_position([0.1, 0.25, 0.8, 0.65])
            else:
                # Reset to grid layout
                self.ax1.set_position([0.05, 0.4, 0.42, 0.5])
            self.fig.canvas.draw()

    def reset(self):
        """Reset simulations to initial conditions."""
        self.setup_simulations()
        # Re-create artists with new masses
        for artist in self.bodies1 + self.bodies2:
            artist.remove()
        self.create_artists()
        self.title.set_text(f'Three-Body Problem: {self.description}')

    def compute_divergence(self):
        """Calculate distance between corresponding bodies in both simulations."""
        total_dist = 0
        for i in range(3):
            dist = np.linalg.norm(self.sim1.positions[i] - self.sim2.positions[i])
            total_dist += dist
        return total_dist

    def update(self, frame):
        """Animation update function."""
        if not self.paused:
            # Take multiple physics steps per frame for smoother simulation
            steps = int(10 * self.speed_multiplier)
            for _ in range(steps):
                self.sim1.step(self.dt)
                self.sim2.step(self.dt)

            # Track divergence
            div = self.compute_divergence()
            self.divergence_history.append(max(div, 1e-10))  # Avoid log(0)
            self.time_history.append(self.sim1.time)

        # Update body positions
        for i in range(3):
            self.bodies1[i].set_offsets([self.sim1.positions[i]])
            self.bodies2[i].set_offsets([self.sim2.positions[i]])

        # Update trails
        if self.show_trails:
            for i in range(3):
                if len(self.sim1.trail_history[i]) > 1:
                    trail = np.array(self.sim1.trail_history[i])
                    self.trails1[i].set_data(trail[:, 0], trail[:, 1])
                if len(self.sim2.trail_history[i]) > 1:
                    trail = np.array(self.sim2.trail_history[i])
                    self.trails2[i].set_data(trail[:, 0], trail[:, 1])
        else:
            for t in self.trails1 + self.trails2:
                t.set_data([], [])

        # Update center of mass
        com1 = self.sim1.get_center_of_mass()
        com2 = self.sim2.get_center_of_mass()
        self.com1.set_offsets([com1])
        self.com2.set_offsets([com2])

        # Update divergence plot
        if len(self.divergence_history) > 1:
            self.div_line.set_data(self.time_history, self.divergence_history)
            self.ax_div.relim()
            self.ax_div.autoscale_view()
            self.ax_div.set_yscale('log')

        # Update axis limits based on body positions
        all_pos = np.vstack([self.sim1.positions, self.sim2.positions])
        margin = 2.0
        xlim = [all_pos[:, 0].min() - margin, all_pos[:, 0].max() + margin]
        ylim = [all_pos[:, 1].min() - margin, all_pos[:, 1].max() + margin]

        # Keep aspect ratio
        x_range = xlim[1] - xlim[0]
        y_range = ylim[1] - ylim[0]
        max_range = max(x_range, y_range)
        x_center = (xlim[0] + xlim[1]) / 2
        y_center = (ylim[0] + ylim[1]) / 2

        for ax in [self.ax1, self.ax2]:
            ax.set_xlim(x_center - max_range/2, x_center + max_range/2)
            ax.set_ylim(y_center - max_range/2, y_center + max_range/2)

        # Update info text
        energy1 = self.sim1.get_energy()
        energy2 = self.sim2.get_energy()
        speed_str = f'{self.speed_multiplier:.1f}x' if self.speed_multiplier != 1.0 else ''
        pause_str = ' [PAUSED]' if self.paused else ''

        self.info_text1.set_text(f'Time: {self.sim1.time:.1f}{pause_str}\nEnergy: {energy1:.4f}\n{speed_str}')
        self.info_text2.set_text(f'Divergence: {self.divergence_history[-1] if self.divergence_history else 0:.2e}')

        return (self.bodies1 + self.bodies2 + self.trails1 + self.trails2 +
                [self.com1, self.com2, self.div_line, self.info_text1, self.info_text2])

    def run(self):
        """Start the animation."""
        self.anim = FuncAnimation(
            self.fig, self.update, frames=None,
            interval=33,  # ~30 FPS
            blit=False,   # Needed for axis limit updates
            cache_frame_data=False
        )
        plt.show()


# =============================================================================
# Main
# =============================================================================

if __name__ == '__main__':
    print(__doc__)
    print("\nStarting visualization...")
    print("Watch how the two simulations start identical, then diverge!")
    print()

    viz = ThreeBodyVisualizer()
    viz.run()
