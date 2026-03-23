#!/usr/bin/env python
"""
Quick setup script to verify test dependencies and run tests.
Run from the cognitive_load_models directory:
    python tests/run_tests.py
"""

import subprocess
import sys
from pathlib import Path


def check_and_install_dependencies():
    """Check for required test dependencies and install if needed."""
    required_packages = {
        "pytest": "pytest",
        "numpy": "numpy",
        "pandas": "pandas",
        "scipy": "scipy",
        "pywt": "PyWavelets",
    }

    print("Checking test dependencies...")
    missing_packages = []

    for import_name, pip_name in required_packages.items():
        try:
            __import__(import_name)
            print(f"  ✓ {pip_name} installed")
        except ImportError:
            print(f"  ✗ {pip_name} NOT found")
            missing_packages.append(pip_name)

    if missing_packages:
        print(
            "The following packages are missing and should be installed to run the tests:"
        )
        for pkg in missing_packages:
            print(f"  - {pkg}")


def run_tests(verbose=True, coverage=False):
    """Run pytest tests."""
    test_file = Path(__file__).parent / "test_pupil_frequency_features.py"

    if not test_file.exists():
        print(f"Error: Test file not found at {test_file}")
        return False

    cmd = [sys.executable, "-m", "pytest", str(test_file)]

    if verbose:
        cmd.append("-v")

    if coverage:
        cmd.extend(
            ["--cov=cognitive_models", "--cov-report=html", "--cov-report=term-missing"]
        )

    print(f"\nRunning tests from {test_file}...")
    print(f"Command: {' '.join(cmd)}\n")

    result = subprocess.run(cmd)
    return result.returncode == 0


if __name__ == "__main__":
    check_and_install_dependencies()

    # Run tests with verbose output
    success = run_tests(verbose=True, coverage=False)

    if success:
        print("\n✓ All tests passed!")
    else:
        print("\n✗ Some tests failed. See output above.")

    sys.exit(0 if success else 1)
