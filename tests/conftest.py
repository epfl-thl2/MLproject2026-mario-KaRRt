"""Shared pytest configuration.

Tests that drive the emulator need stable-retro and the ROM, which are not installed in CI (the ROM
is never committed). They skip themselves there (`needs_game` in test_labels.py, `importorskip` in
test_guidance.py); every other test runs everywhere, since `smk.env` imports stable-retro lazily.
"""
