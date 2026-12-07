"""
Driver models for the other cars in the unseen test conditions.

Why our own class: highway-env's built-in AggressiveVehicle is overwritten when traffic
is created (randomize_behavior() replaces its settings with random ones), so it does not
actually drive aggressively. Instead we take the standard driver model used in training
(IDMVehicle) and change only the settings below.
"""
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.controller import ControlledVehicle


class AggressiveDriver(IDMVehicle):
    #                                                   training traffic -> aggressive
    TIME_WANTED = 0.8                                 # 1.5 s  -> 0.8 s   follows closer in time
    DISTANCE_WANTED = 2.0 + ControlledVehicle.LENGTH  # 10 m   -> 7 m     leaves less space when stopped
    COMFORT_ACC_MAX = 4.0                             # 3      -> 4 m/s2  speeds up harder
    COMFORT_ACC_MIN = -7.0                            # -5     -> -7 m/s2 brakes harder
    LANE_CHANGE_MIN_ACC_GAIN = 0.05                   # 0.2    -> 0.05    changes lane for smaller gains
    LANE_CHANGE_MAX_BRAKING_IMPOSED = 4.0             # 2      -> 4 m/s2  cuts in front of others more sharply