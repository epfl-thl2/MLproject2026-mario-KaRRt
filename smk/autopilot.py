"""Ray-casting autopilot that drives from the RAM road map.

Not a learned model: it exists to produce driver-independent reference laps and to run
closed-loop tests. It accelerates, steers towards the longest free ray, and eases off
when the road straight ahead is short.
"""
import numpy as np

from smk.track import POS_PER_TILE, heading_from_direction, road_mask

RAY_OFFSETS = np.deg2rad(np.arange(-60, 61, 10))


def ray_length(road, x, y, angle, max_len=40.0, step=0.5):
    dx, dy = np.sin(angle), -np.cos(angle)
    d = 0.0
    while d < max_len:
        tx, ty = int(x + dx * d), int(y + dy * d)
        if not (0 <= tx < 128 and 0 <= ty < 128) or not road[ty, tx]:
            break
        d += step
    return d


class Autopilot:
    # Defaults from a grid search on Mario Circuit 1: 99.8 % of the lap on road, 17.8 s.
    def __init__(self, physics_map, brake_distance=18, brake_speed=550, deadband_deg=5):
        self.road = road_mask(physics_map)
        self.brake_distance = brake_distance
        self.brake_speed = brake_speed
        self.deadband = np.deg2rad(deadband_deg)

    def buttons(self, info):
        x, y = info["kart_x"] / POS_PER_TILE, info["kart_y"] / POS_PER_TILE
        heading = heading_from_direction(info["direction"])
        lengths = np.array([ray_length(self.road, x, y, heading + o) for o in RAY_OFFSETS])
        best = RAY_OFFSETS[np.argmax(lengths - 0.02 * np.abs(np.rad2deg(RAY_OFFSETS)))]
        ahead = lengths[len(RAY_OFFSETS) // 2]
        btns = [] if (ahead < self.brake_distance and info["speed"] > self.brake_speed) else ["B"]
        if best < -self.deadband:
            btns.append("LEFT")
        elif best > self.deadband:
            btns.append("RIGHT")
        return btns
