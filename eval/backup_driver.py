"""
Backup driver: a simple, careful, rule-based driver that plays the role of the
human who takes over when the agent asks for help.

It is allowed to read the simulator's true positions and speeds (a human
driver also sees the road directly). It uses the same five actions as the agents.

Rules, checked every step (1 step = 1 second):
  1. Is the car ahead in my lane a danger?  (too close, or I will reach it soon)
  2. If yes: move to a next lane that is clearly free (room ahead AND no fast
     car coming from behind). If both next lanes are free, take the one with more room.
  3. Otherwise keep the lane, and choose the speed with IDM: the standard car-following
     model that highway-env's own traffic uses, with its careful default settings
     (keep 1.5 s and at least 10 m to the car ahead, brake up to 5 m/s2 normally,
     harder when needed). Cruise speed 25 m/s.
     Unlike the agents (lowest speed 20 m/s), the backup may slow down to any speed,
     like a human taking over. It sets the speed controller's target directly.
"""
import numpy as np

LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER = 0, 1, 2, 3, 4

# Rule thresholds (chosen on separate practice roads, never on the 100 test roads)
DANGER_GAP_M = 25.0         # car ahead closer than this -> danger
DANGER_TIME_S = 5.0         # I reach the car ahead within this time -> danger
FREE_AHEAD_M = 30.0         # a next lane needs at least this much room ahead
FREE_BEHIND_M = 15.0        # ... and at least this much room behind
FREE_BEHIND_TIME_S = 4.0    # ... and a car behind must not reach me within this time
CRUISE_MPS = 25.0


def _gap(ego, other):
    """Free road (m) between ego and a car ahead (+) or behind (-), bumper to bumper."""
    if other is None:
        return np.inf
    return abs(ego.lane_distance_to(other)) - ego.LENGTH


def _ahead_behind(road, ego, lane_index):
    return road.neighbour_vehicles(ego, lane_index)


def _danger(ego, front):
    if front is None:
        return False
    gap = _gap(ego, front)
    closing = ego.speed - front.speed
    return gap < DANGER_GAP_M or (closing > 0 and gap / closing < DANGER_TIME_S)


def _lane_free(road, ego, lane_index):
    front, rear = _ahead_behind(road, ego, lane_index)
    if _gap(ego, front) < FREE_AHEAD_M:
        return False, 0.0
    if front is not None and front.speed < ego.speed and _danger(ego, front):
        return False, 0.0
    if rear is not None:
        gap_b = _gap(ego, rear)
        closing_b = rear.speed - ego.speed
        if gap_b < FREE_BEHIND_M or (closing_b > 0 and gap_b / closing_b < FREE_BEHIND_TIME_S):
            return False, 0.0
    return True, _gap(ego, front)


# IDM settings: highway-env's IDMVehicle defaults
IDM_TIME_GAP_S = 1.5
IDM_MIN_GAP_M = 10.0
IDM_ACC = 3.0
IDM_COMFORT_BRAKE = 5.0
IDM_DELTA = 4.0


def idm_target_speed(ego, front):
    """Speed to aim for over the next second, from the IDM car-following rule."""
    v = max(ego.speed, 0.0)
    acc = 1 - (v / CRUISE_MPS) ** IDM_DELTA
    if front is not None:
        gap = max(_gap(ego, front), 0.1)
        dv = v - front.speed
        wanted = IDM_MIN_GAP_M + v * IDM_TIME_GAP_S + v * dv / (2 * np.sqrt(IDM_ACC * IDM_COMFORT_BRAKE))
        acc -= (max(wanted, 0.0) / gap) ** 2
    return float(np.clip(v + IDM_ACC * acc * 1.0, 0.0, CRUISE_MPS))


class BackupDriver:
    def __call__(self, obs, env):
        u = env.unwrapped
        ego, road = u.vehicle, u.road
        lane = ego.target_lane_index          # the lane ego is in (or moving to)
        front, _ = _ahead_behind(road, ego, lane)

        if _danger(ego, front):
            options = []
            n_lanes = len(road.network.all_side_lanes(lane))
            for action, new_id in ((LANE_LEFT, lane[2] - 1), (LANE_RIGHT, lane[2] + 1)):
                if 0 <= new_id < n_lanes:
                    free, room = _lane_free(road, ego, (lane[0], lane[1], new_id))
                    if free:
                        options.append((room, action))
            if options:
                return max(options)[1]

        # keep the lane; IDLE keeps the target speed we set here
        ego.target_speed = idm_target_speed(ego, front)
        return IDLE