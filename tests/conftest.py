"""Shared pytest configuration.

Tests that drive the emulator need stable-retro and the ROM, which are not installed in CI (the ROM
is never committed). They are skipped there; every other test runs everywhere.
"""
import importlib.util

collect_ignore = [] if importlib.util.find_spec("stable_retro") else ["test_labels.py"]
