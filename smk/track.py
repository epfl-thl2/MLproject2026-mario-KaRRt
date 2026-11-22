"""Track geometry from the RAM physics map (128x128 tiles, 1 tile = 8 px = 32 position units)."""
import numpy as np
from scipy.ndimage import distance_transform_edt

POS_PER_TILE = 32

# Physics codes -> category, following MariFlow's SMKScreen.lua table.
ROAD = {0x40, 0x42, 0x44, 0x46, 0x48, 0x4A, 0x4C, 0x4E, 0x50,  # road surfaces
        0x1E, 0x10, 0x12, 0x14, 0x16, 0x1A, 0x1C}              # start line, jump, bumps, ?-box, boost, coin
OFFROAD = {0x52, 0x54, 0x56, 0x58, 0x5A, 0x5C, 0x5E, 0x18}    # loose dirt, dirt/grass, snow, ..., oil
HAZARD = {0x80, 0x82, 0x84, 0x26, 0x22, 0x20, 0x24, 0x28}     # walls, out-of-bounds, deep water, pits, lava

SURFACE_ROAD, SURFACE_OFFROAD, SURFACE_HAZARD, SURFACE_UNKNOWN = 0, 1, 2, 3


def surface_category(codes):
    codes = np.asarray(codes)
    out = np.full(codes.shape, SURFACE_UNKNOWN, dtype=np.int8)
    out[np.isin(codes, list(ROAD))] = SURFACE_ROAD
    out[np.isin(codes, list(OFFROAD))] = SURFACE_OFFROAD
    out[np.isin(codes, list(HAZARD))] = SURFACE_HAZARD
    return out


def road_mask(physics_map):
    return np.isin(physics_map, list(ROAD))


def signed_road_margin_map(physics_map):
    """Per tile: distance (tiles) to the nearest non-road tile if on road (>0), minus the
    distance to the nearest road tile if off road (<0)."""
    road = road_mask(physics_map)
    inside = distance_transform_edt(road)
    outside = distance_transform_edt(~road)
    return np.where(road, inside, -outside).astype(np.float32)


def sample(grid, x, y):
    """Nearest-tile lookup with clipping; x, y in tile units."""
    xi = np.clip(np.asarray(x).astype(int), 0, grid.shape[1] - 1)
    yi = np.clip(np.asarray(y).astype(int), 0, grid.shape[0] - 1)
    return grid[yi, xi]


def heading_from_direction(direction):
    """RAM direction byte (256 per turn, 0 = north, clockwise) -> radians, same convention."""
    return np.asarray(direction) / 256 * 2 * np.pi


def wrap_angle(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi
