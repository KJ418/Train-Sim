import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class SlopeSection:
    """Class representing a slope section of the railway line"""
    starting_mileage: float  # km
    destination_mileage: float  # km
    slope_value: float  # ‰ (per thousand)
    
    @property
    def slope_length(self) -> float:
        """Calculate the length of the slope section"""
        return self.destination_mileage - self.starting_mileage
    
    def is_in_section(self, position: float) -> bool:
        """Check if a position is within this slope section"""
        return self.starting_mileage <= position <= self.destination_mileage


@dataclass
class CurveSection:
    """Class representing a curve section of the railway line"""
    starting_mileage: float  # km
    destination_mileage: float  # km
    curve_radius: float  # m
    steering_angle: float  # degrees
    
    def is_in_section(self, position: float) -> bool:
        """Check if a position is within this curve section"""
        return self.starting_mileage <= position <= self.destination_mileage


class CRH3Train:
    """Class representing a CRH3 high-speed train"""
    
    def __init__(self):
        # Train parameters
        self.mass = 410.0  # tons (M)
        self.rotating_mass_coefficient = 0.06  # r
        self.gravity = 9.8  # m/s²
        self.max_power = 8800.0  # kW
        self.max_speed = 300.0  # km/h
        self.max_traction_speed = 106.7  # km/h for constant force region
        
        # State variables
        self.current_position = 0.0  # m
        self.current_speed = 0.0  # km/h
        self.current_acceleration = 0.0  # m/s²
        self.time_elapsed = 0.0  # s
        
        # Speed limits
        self.vehicle_speed_limit = 300.0  # km/h
        self.line_speed_limit = 300.0  # km/h
        self.minimum_speed_limit = 0.0  # km/h
        
        # Working condition (0: traction, 1: coasting, 2: braking)
        self.working_condition = 0
        
        # History for plotting
        self.position_history = []
        self.speed_history = []
        self.acceleration_history = []
        self.time_history = []
    
    def basic_resistance(self, speed_kmh: float) -> float:
        """
        Calculate basic resistance (W_JB) using Davis equation
        W_JB = 0.79 + 0.006358*V + 0.0001152*V² (N/kN)
        """
        return 0.79 + 0.006358 * speed_kmh + 0.0001152 * speed_kmh**2
    
    def additional_resistance(self, slope: float, curve_radius: float, 
                            tunnel_length: float = 0.0) -> float:
        """
        Calculate additional resistance (W_FJ)
        W_FJ = i + 600/R + 0.00013*L_s (N/kN)
        """
        curve_resistance = 600.0 / curve_radius if curve_radius > 0 else 0.0
        tunnel_resistance = 0.00013 * tunnel_length
        return slope + curve_resistance + tunnel_resistance
    
    def traction_force(self, speed_kmh: float) -> float:
        """
        Calculate traction force based on speed
        F = 299 - 0.281*V for 5 ≤ V ≤ 106.7 km/h (constant force region)
        F = 3.6*P/V for 106.7 < V ≤ 300 km/h (constant power region)
        """
        if speed_kmh < 5.0:
            return 299.0  # Maximum starting traction
        elif speed_kmh <= self.max_traction_speed:
            # Constant force region
            return 299.0 - 0.281 * speed_kmh
        else:
            # Constant power region
            return (3.6 * self.max_power) / speed_kmh
    
    def electric_braking_force(self, speed_kmh: float) -> float:
        """
        Calculate electric braking force
        B_0 varies with speed
        """
        if speed_kmh <= 5.0:
            return 0.0
        elif speed_kmh <= 106.7:
            return 250.0  # Approximate constant electric braking
        else:
            return (3.6 * 7000.0) / speed_kmh  # Reduced power for braking
    
    def air_braking_force(self, emergency: bool = False) -> float:
        """
        Calculate air braking force
        B_1 = M * (1 + r) * β
        """
        if emergency:
            beta = 1.35  # m/s² for emergency braking
        else:
            beta = 0.75  # m/s² for common braking
        return self.mass * (1 + self.rotating_mass_coefficient) * beta
    
    def calculate_acceleration(self, speed_kmh: float, slope: float, 
                             curve_radius: float, tunnel_length: float = 0.0) -> float:
        """
        Calculate train acceleration based on Newton's second law
        a = (F - W_JB - W_FJ - B) / [M(1+r)]
        """
        speed_ms = speed_kmh / 3.6
        
        # Calculate forces
        w_jb = self.basic_resistance(speed_kmh) * self.mass * self.gravity / 1000.0
        w_fj_coefficient = self.additional_resistance(slope, curve_radius, tunnel_length)
        w_fj = w_fj_coefficient * self.mass * self.gravity / 1000.0
        
        if self.working_condition == 0:  # Traction
            traction = self.traction_force(speed_kmh) * 1000.0  # Convert to N
            braking = 0.0
        elif self.working_condition == 1:  # Coasting
            traction = 0.0
            braking = 0.0
        else:  # Braking
            traction = 0.0
            electric_brake = self.electric_braking_force(speed_kmh) * 1000.0
            air_brake = self.air_braking_force(emergency=False) * 1000.0
            braking = electric_brake + air_brake
        
        # Calculate net force
        net_force = traction - w_jb - w_fj - braking
        
        # Calculate acceleration
        effective_mass = self.mass * 1000.0 * (1 + self.rotating_mass_coefficient)
        acceleration = net_force / effective_mass
        
        return acceleration
    
    def update_state(self, dt: float, slope: float, curve_radius: float = float('inf')):
        """Update train state using Euler integration"""
        # Calculate acceleration
        self.current_acceleration = self.calculate_acceleration(
            self.current_speed, slope, curve_radius
        )
        
        # Update speed (km/h)
        speed_ms = self.current_speed / 3.6
        speed_ms += self.current_acceleration * dt
        self.current_speed = speed_ms * 3.6
        
        # Apply speed limits
        self.current_speed = max(0.0, min(self.current_speed, 
                                         min(self.vehicle_speed_limit, 
                                             self.line_speed_limit)))
        
        # Update position (convert to meters)
        self.current_position += speed_ms * dt
        
        # Update time
        self.time_elapsed += dt
        
        # Store history
        self.position_history.append(self.current_position)
        self.speed_history.append(self.current_speed)
        self.acceleration_history.append(self.current_acceleration)
        self.time_history.append(self.time_elapsed)
    
    def reset(self, initial_speed: float = 0.0, initial_position: float = 0.0):
        """Reset train to initial conditions"""
        self.current_position = initial_position
        self.current_speed = initial_speed
        self.current_acceleration = 0.0
        self.time_elapsed = 0.0
        self.working_condition = 0
        
        self.position_history = []
        self.speed_history = []
        self.acceleration_history = []
        self.time_history = []


class RailwayLine:
    """Class representing a railway line with slopes and curves"""
    
    def __init__(self, starting_mileage: float, ending_mileage: float):
        self.starting_mileage = starting_mileage  # km
        self.ending_mileage = ending_mileage  # km
        self.total_length = (ending_mileage - starting_mileage) * 1000.0  # m
        
        self.slope_sections: List[SlopeSection] = []
        self.curve_sections: List[CurveSection] = []
        self.speed_limits: List[Tuple[float, float, float]] = []  # (start, end, limit)
    
    def add_slope(self, starting_km: float, ending_km: float, slope_value: float):
        """Add a slope section to the line"""
        self.slope_sections.append(
            SlopeSection(starting_km, ending_km, slope_value)
        )
    
    def add_curve(self, starting_km: float, ending_km: float, radius: float):
        """Add a curve section to the line"""
        self.curve_sections.append(
            CurveSection(starting_km, ending_km, radius, 0.0)
        )
    
    def add_speed_limit(self, start_km: float, end_km: float, limit_kmh: float):
        """Add a speed limit section"""
        self.speed_limits.append((start_km, end_km, limit_kmh))
    
    def get_slope_at_position(self, position_m: float) -> float:
        """Get the slope value at a given position (in meters from start)"""
        position_km = self.starting_mileage + position_m / 1000.0
        
        for slope in self.slope_sections:
            if slope.is_in_section(position_km):
                return slope.slope_value
        return 0.0  # Default flat
    
    def get_curve_radius_at_position(self, position_m: float) -> float:
        """Get the curve radius at a given position"""
        position_km = self.starting_mileage + position_m / 1000.0
        
        for curve in self.curve_sections:
            if curve.is_in_section(position_km):
                return curve.curve_radius
        return float('inf')  # Straight line
    
    def get_speed_limit_at_position(self, position_m: float) -> float:
        """Get the speed limit at a given position"""
        position_km = self.starting_mileage + position_m / 1000.0
        
        for start, end, limit in self.speed_limits:
            if start <= position_km <= end:
                return limit
        return 300.0  # Default max speed


class TrainSimulator:
    """Simulator for high-speed train operation"""
    
    def __init__(self, train: CRH3Train, line: RailwayLine):
        self.train = train
        self.line = line
    
    def simulate_time_saving_mode(self, dt: float = 0.1, target_speed: float = 250.0):
        """
        Simulate train operation in time-saving mode
        dt: time step in seconds
        target_speed: target cruising speed in km/h
        """
        self.train.reset(initial_speed=0.0, initial_position=0.0)
        
        while self.train.current_position < self.line.total_length:
            # Get current line conditions
            slope = self.line.get_slope_at_position(self.train.current_position)
            curve_radius = self.line.get_curve_radius_at_position(
                self.train.current_position
            )
            speed_limit = self.line.get_speed_limit_at_position(
                self.train.current_position
            )
            
            # Update train speed limit based on line
            self.train.line_speed_limit = speed_limit
            
            # Determine working condition
            if self.train.current_speed < target_speed * 0.95:
                self.train.working_condition = 0  # Traction
            elif self.train.current_speed > min(target_speed, speed_limit):
                self.train.working_condition = 2  # Braking
            else:
                self.train.working_condition = 1  # Coasting
            
            # Update train state
            self.train.update_state(dt, slope, curve_radius)
        
        print(f"Simulation completed!")
        print(f"Total time: {self.train.time_elapsed:.1f} seconds")
        print(f"Total distance: {self.train.current_position/1000.0:.2f} km")
    
    def plot_results(self):
        """Plot simulation results"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Distance-Speed curve
        axes[0, 0].plot(np.array(self.train.position_history)/1000.0, 
                       self.train.speed_history, 'b-', linewidth=2, 
                       label='Train Speed')
        axes[0, 0].axhline(y=self.train.vehicle_speed_limit, color='r', 
                          linestyle='--', label='Vehicle Speed Limit')
        axes[0, 0].set_xlabel('Distance (km)')
        axes[0, 0].set_ylabel('Speed (km/h)')
        axes[0, 0].set_title('Distance-Speed Curve')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
        
        # Distance-Acceleration curve
        axes[0, 1].plot(np.array(self.train.position_history)/1000.0, 
                       self.train.acceleration_history, 'g-', linewidth=2)
        axes[0, 1].set_xlabel('Distance (km)')
        axes[0, 1].set_ylabel('Acceleration (m/s²)')
        axes[0, 1].set_title('Distance-Acceleration Curve')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Time-Distance curve
        axes[1, 0].plot(self.train.time_history, 
                       np.array(self.train.position_history)/1000.0, 
                       'purple', linewidth=2)
        axes[1, 0].set_xlabel('Time (s)')
        axes[1, 0].set_ylabel('Distance (km)')
        axes[1, 0].set_title('Time-Distance Curve')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Distance-Slope curve
        positions_km = np.linspace(0, self.line.total_length/1000.0, 1000)
        slopes = [self.line.get_slope_at_position(p*1000.0) for p in positions_km]
        axes[1, 1].plot(positions_km, slopes, 'orange', linewidth=2)
        axes[1, 1].set_xlabel('Distance (km)')
        axes[1, 1].set_ylabel('Slope (‰)')
        axes[1, 1].set_title('Distance-Slope Curve')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


# Example usage: Guilin West Station - Yangshuo Station simulation
if __name__ == "__main__":
    # Create railway line (Guilin West to Yangshuo)
    line = RailwayLine(starting_mileage=950.620, ending_mileage=1072.469)
    
    # Add example slope sections (simplified, actual line has 51 sections)
    line.add_slope(950.620, 960.0, 5.0)
    line.add_slope(960.0, 980.0, -3.0)
    line.add_slope(980.0, 1000.0, 8.0)
    line.add_slope(1000.0, 1020.0, -5.0)
    line.add_slope(1020.0, 1040.0, 2.0)
    line.add_slope(1040.0, 1060.0, -4.0)
    line.add_slope(1060.0, 1072.469, 3.0)
    
    # Add example curve sections (actual line has 13 sections)
    line.add_curve(970.0, 975.0, 5000.0)
    line.add_curve(1010.0, 1015.0, 4500.0)
    line.add_curve(1050.0, 1055.0, 6000.0)
    
    # Create train
    train = CRH3Train()
    
    # Create simulator
    simulator = TrainSimulator(train, line)
    
    # Run simulation in time-saving mode
    print("Running CRH3 train simulation (Guilin West - Yangshuo)")
    print("=" * 60)
    simulator.simulate_time_saving_mode(dt=0.1, target_speed=250.0)
    
    # Plot results
    simulator.plot_results()