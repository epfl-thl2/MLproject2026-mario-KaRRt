"""Keyboard bindings and display scale for the live copilot."""
import pygame

KEYMAP = {
    pygame.K_UP: "UP", pygame.K_DOWN: "DOWN", pygame.K_LEFT: "LEFT", pygame.K_RIGHT: "RIGHT",
    pygame.K_x: "B", pygame.K_z: "Y", pygame.K_s: "A", pygame.K_a: "X",
    pygame.K_q: "L", pygame.K_w: "R", pygame.K_RETURN: "START", pygame.K_RSHIFT: "SELECT",
}
SCALE = 3
