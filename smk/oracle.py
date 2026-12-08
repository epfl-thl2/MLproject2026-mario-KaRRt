"""Online (frame-by-frame) labels from RAM: the 'oracle' perception for the guidance policy.

Computes the same quantities as smk.labels.compute_labels, but causally, one frame at a time,
so it can run live inside the emulator loop. Differences from the offline labels:
speed uses a trailing (not centred) average, so `time_to_turn` / `warning` can differ by a frame
or two (tested in tests/test_guidance.py).
"""
from collections import deque

import numpy as np

from smk.guidance import Perception
from smk.labels import (HORIZONS, MAX_TIME, PROJ_TELEPORT, SPEED_SMOOTH, WARN_WINDOW, bearing_to_line,
                        next_turn, project_point, turn_class)
from smk.track import POS_PER_TILE, heading_from_direction, sample, signed_road_margin_map, wrap_angle


class OracleLabeler:
    def __init__(self, ref, physics_map, fps=60):
        self.ref = ref
        self.margin_map = signed_road_margin_map(physics_map)
        self.fps = fps
        self.prev_idx = None
        self.steps = deque(maxlen=SPEED_SMOOTH)
        self.prev_xy = None
        self.progress = 0.0          # unwrapped distance along the line (tiles), for metrics
        self._prev_s = None

    def update(self, info):
        """Feed one frame of RAM info; returns a dict of labels for this frame."""
        xy = np.array([info["kart_x"], info["kart_y"]], float) / POS_PER_TILE
        step = 0.0
        if self.prev_xy is not None:
            step = float(np.hypot(*(xy - self.prev_xy)))
            self.steps.append(step if step <= PROJ_TELEPORT else 0.0)  # ignore respawn jumps
        self.prev_xy = xy
        ref = self.ref
        self.prev_idx = k = project_point(ref, xy, self.prev_idx, step)
        s = ref.s[k]
        if self._prev_s is not None:
            ds = (s - self._prev_s + ref.length / 2) % ref.length - ref.length / 2
            self.progress += ds
        self._prev_s = s

        line_h = ref.heading_at(np.array([s]))[0]
        kart_h = heading_from_direction(info["direction"])
        normal = np.array([np.cos(line_h), np.sin(line_h)])
        lab = {"s": s, "lateral_offset": float((xy - ref.xy[k]) @ normal),
               "heading_error": float(wrap_angle(kart_h - line_h))}
        lab["wrong_way"] = abs(lab["heading_error"]) > np.deg2rad(120) or bool(info["turned_around"] & 0x10)
        for d in HORIZONS:
            future = ref.heading_at(np.array([s + d]))[0]
            lab[f"turn_ahead_{d}"] = future - line_h
            lab[f"turn_class_{d}"] = int(turn_class(np.array(future - line_h), d))
            lab[f"steer_needed_{d}"] = float(wrap_angle(future - kart_h))
            lab[f"steer_to_line_{d}"] = float(bearing_to_line(ref, s, xy, kart_h, d)[0])
        speed = (np.mean(self.steps) * self.fps) if self.steps else 0.0
        dist, direction, angle, inside = next_turn(ref, np.array([s]))
        ttt = min(dist[0] / speed, MAX_TIME) if speed > 0.5 else MAX_TIME
        lab.update(speed=speed, next_turn_dist=float(dist[0]), next_turn_dir=int(direction[0]),
                   next_turn_angle=float(angle[0]),
                   in_turn=bool(inside[0]), time_to_turn=ttt,
                   turn_warning=WARN_WINDOW[0] <= ttt <= WARN_WINDOW[1],
                   road_margin=float(sample(self.margin_map, xy[0], xy[1])))
        return lab

    @staticmethod
    def perception(lab, t):
        """Labels -> the Perception the guidance policy consumes (probabilities are 0/1)."""
        return Perception(
            t=t,
            turn_class_8=lab["turn_class_8"], turn_class_16=lab["turn_class_16"],
            turn_class_32=lab["turn_class_32"],
            warning_p=float(lab["turn_warning"]), wrong_way_p=float(lab["wrong_way"]),
            road_margin=lab["road_margin"], steer_side=int(np.sign(lab["steer_to_line_8"])),
            next_turn_dir=lab["next_turn_dir"], next_turn_angle=lab["next_turn_angle"],
            moving=lab["speed"] > 2.0, steer_angle=lab["steer_to_line_8"],
        )
