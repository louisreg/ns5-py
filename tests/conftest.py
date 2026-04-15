"""Configuration for pytest."""

import sys
import os

# Add src to path so tests can import ns5_py
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
