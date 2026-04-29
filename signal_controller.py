import time
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta

class TrafficSignalController:
    def __init__(self):
        self.signal_timers = {}
        self.current_green_lane = None
        self.last_switch_time = time.time()
        self.min_green_time = 10  # Minimum green light duration in seconds
        self.max_green_time = 60  # Maximum green light duration in seconds
        self.yellow_time = 3      # Yellow light duration in seconds
        self.red_clearance_time = 2  # All red clearance time in seconds
        self.signal_state = "green"  # Current signal state: green, yellow, red
        self.cycle_start_time = time.time()
        
    def initialize_signals(self, lane_names: List[str]) -> bool:
        """Initialize signal timers for all lanes"""
        if not lane_names:
            return False
            
        # Reset all timers
        self.signal_timers = {}
        
        # Set first lane as green, others as red
        for i, lane in enumerate(lane_names):
            if i == 0:
                self.signal_timers[lane] = {
                    'state': 'green',
                    'remaining_time': self.min_green_time,
                    'last_update': time.time()
                }
                self.current_green_lane = lane
            else:
                self.signal_timers[lane] = {
                    'state': 'red',
                    'remaining_time': 0,
                    'last_update': time.time()
                }
        
        self.last_switch_time = time.time()
        self.cycle_start_time = time.time()
        return True
    
    def update_signal_timing(self, vehicle_counts: Dict[str, int]) -> Dict[str, Dict]:
        """Update signal timing based on current vehicle counts"""
        current_time = time.time()
        
        if not self.signal_timers or not self.current_green_lane:
            return self.signal_timers
        
        # Calculate time since last update
        time_elapsed = current_time - self.last_switch_time
        
        # Update remaining time for current green lane
        if self.current_green_lane in self.signal_timers:
            self.signal_timers[self.current_green_lane]['remaining_time'] = max(0, 
                self.signal_timers[self.current_green_lane]['remaining_time'] - time_elapsed)
        
        # Check if it's time to switch signals
        should_switch = self._should_switch_signal(vehicle_counts, time_elapsed)
        
        if should_switch:
            self._switch_to_next_lane(vehicle_counts)
        
        self.last_switch_time = current_time
        return self.signal_timers
    
    def _should_switch_signal(self, vehicle_counts: Dict[str, int], time_elapsed: float) -> bool:
        """Determine if signal should switch based on traffic conditions"""
        if not self.current_green_lane or self.current_green_lane not in self.signal_timers:
            return True
        
        current_signal = self.signal_timers[self.current_green_lane]
        current_count = vehicle_counts.get(self.current_green_lane, 0)
        
        # Minimum green time not reached
        if time_elapsed < self.min_green_time:
            return False
        
        # Maximum green time reached
        if time_elapsed >= self.max_green_time:
            return True
        
        # No vehicles in current lane and other lanes have vehicles
        if current_count == 0:
            other_lanes_have_vehicles = any(
                count > 0 for lane, count in vehicle_counts.items() 
                if lane != self.current_green_lane
            )
            if other_lanes_have_vehicles:
                return True
        
        # Adaptive timing based on traffic density
        if time_elapsed >= self.min_green_time:
            # Calculate priority for other lanes
            max_other_count = max(
                (count for lane, count in vehicle_counts.items() 
                 if lane != self.current_green_lane), 
                default=0
            )
            
            # Switch if other lanes have significantly more vehicles
            if max_other_count > current_count + 2:
                return True
        
        return False
    
    def _switch_to_next_lane(self, vehicle_counts: Dict[str, int]) -> None:
        """Switch signal to the next lane with highest priority"""
        # Set current lane to red
        if self.current_green_lane in self.signal_timers:
            self.signal_timers[self.current_green_lane]['state'] = 'red'
            self.signal_timers[self.current_green_lane]['remaining_time'] = 0
        
        # Find next lane with highest vehicle count
        next_lane = self._get_next_priority_lane(vehicle_counts)
        
        if next_lane:
            # Calculate green time based on vehicle count
            vehicle_count = vehicle_counts.get(next_lane, 0)
            green_time = self._calculate_green_time(vehicle_count)
            
            # Set new green lane
            self.signal_timers[next_lane] = {
                'state': 'green',
                'remaining_time': green_time,
                'last_update': time.time()
            }
            
            self.current_green_lane = next_lane
            self.last_switch_time = time.time()
    
    def _get_next_priority_lane(self, vehicle_counts: Dict[str, int]) -> Optional[str]:
        """Get the lane with highest priority for next green signal"""
        # Exclude current green lane
        available_lanes = {
            lane: count for lane, count in vehicle_counts.items() 
            if lane != self.current_green_lane
        }
        
        if not available_lanes:
            return None
        
        # Return lane with highest vehicle count
        return max(available_lanes.items(), key=lambda x: x[1])[0]
    
    def _calculate_green_time(self, vehicle_count: int) -> float:
        """Calculate green light duration based on vehicle count"""
        if vehicle_count == 0:
            return self.min_green_time
        
        # Base time + additional time per vehicle
        base_time = self.min_green_time
        additional_time = min(vehicle_count * 2, self.max_green_time - base_time)
        
        return base_time + additional_time
    
    def get_signal_state(self, lane_name: str) -> Dict:
        """Get current signal state for a specific lane"""
        if lane_name not in self.signal_timers:
            return {'state': 'red', 'remaining_time': 0}
        
        return self.signal_timers[lane_name].copy()
    
    def get_all_signals(self) -> Dict[str, Dict]:
        """Get current state of all signals"""
        return self.signal_timers.copy()
    
    def get_current_green_lane(self) -> Optional[str]:
        """Get the currently active green lane"""
        return self.current_green_lane
    
    def force_switch_to_lane(self, lane_name: str) -> bool:
        """Manually switch signal to a specific lane"""
        if lane_name not in self.signal_timers:
            return False
        
        # Set all lanes to red
        for lane in self.signal_timers:
            self.signal_timers[lane]['state'] = 'red'
            self.signal_timers[lane]['remaining_time'] = 0
        
        # Set target lane to green
        self.signal_timers[lane_name] = {
            'state': 'green',
            'remaining_time': self.min_green_time,
            'last_update': time.time()
        }
        
        self.current_green_lane = lane_name
        self.last_switch_time = time.time()
        return True
    
    def get_cycle_info(self) -> Dict:
        """Get information about the current signal cycle"""
        current_time = time.time()
        cycle_duration = current_time - self.cycle_start_time
        
        return {
            'cycle_duration': cycle_duration,
            'current_green_lane': self.current_green_lane,
            'total_lanes': len(self.signal_timers),
            'cycle_start_time': self.cycle_start_time
        }
    
    def reset_cycle(self) -> None:
        """Reset the signal cycle"""
        self.cycle_start_time = time.time()
        self.last_switch_time = time.time()
    
    def set_timing_parameters(self, min_green: int = None, max_green: int = None, 
                            yellow: int = None, red_clearance: int = None) -> None:
        """Update timing parameters"""
        if min_green is not None:
            self.min_green_time = min_green
        if max_green is not None:
            self.max_green_time = max_green
        if yellow is not None:
            self.yellow_time = yellow
        if red_clearance is not None:
            self.red_clearance_time = red_clearance
    
    def get_timing_parameters(self) -> Dict:
        """Get current timing parameters"""
        return {
            'min_green_time': self.min_green_time,
            'max_green_time': self.max_green_time,
            'yellow_time': self.yellow_time,
            'red_clearance_time': self.red_clearance_time
        }
    
    def calculate_efficiency_metrics(self, vehicle_counts_history: List[Dict]) -> Dict:
        """Calculate traffic signal efficiency metrics"""
        if not vehicle_counts_history:
            return {}
        
        total_vehicles = sum(
            sum(counts.values()) for counts in vehicle_counts_history
        )
        
        avg_vehicles_per_cycle = total_vehicles / len(vehicle_counts_history) if vehicle_counts_history else 0
        
        # Calculate average wait time (simplified estimation)
        total_wait_time = 0
        for counts in vehicle_counts_history:
            for lane, count in counts.items():
                if lane != self.current_green_lane:
                    total_wait_time += count * 30  # Estimated 30 seconds wait per vehicle
        
        avg_wait_time = total_wait_time / total_vehicles if total_vehicles > 0 else 0
        
        return {
            'total_vehicles_processed': total_vehicles,
            'average_vehicles_per_cycle': avg_vehicles_per_cycle,
            'estimated_average_wait_time': avg_wait_time,
            'cycle_count': len(vehicle_counts_history)
        }