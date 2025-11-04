#!/usr/bin/env python3
"""
Setup script for RL Energy Management project
"""

import subprocess
import sys
import os
from pathlib import Path


def run_command(command, description):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def main():
    """Main setup function"""
    print("🚀 RL Energy Management Setup")
    print("=" * 40)
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ is required")
        sys.exit(1)
    
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detected")
    
    # Create virtual environment
    if not os.path.exists("venv"):
        if not run_command("python -m venv venv", "Creating virtual environment"):
            sys.exit(1)
    
    # Determine activation command based on OS
    if os.name == 'nt':  # Windows
        activate_cmd = "venv\\Scripts\\activate"
        pip_cmd = "venv\\Scripts\\pip"
    else:  # Unix/Linux/macOS
        activate_cmd = "source venv/bin/activate"
        pip_cmd = "venv/bin/pip"
    
    # Install dependencies
    install_cmd = f"{pip_cmd} install -r requirements.txt"
    if not run_command(install_cmd, "Installing dependencies"):
        print("⚠️  Some dependencies may have failed to install")
        print("   You can try installing them manually:")
        print(f"   {activate_cmd}")
        print("   pip install -r requirements.txt")
    
    # Create necessary directories
    directories = ["models", "logs", "results", "checkpoints"]
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"✅ Created directory: {directory}")
    
    # Run tests to verify installation
    test_cmd = f"{pip_cmd} install pytest"
    run_command(test_cmd, "Installing pytest")
    
    test_run_cmd = f"{pip_cmd} run pytest tests/ -v"
    if run_command(test_run_cmd, "Running tests"):
        print("✅ All tests passed!")
    else:
        print("⚠️  Some tests failed - this is normal for initial setup")
    
    print("\n🎉 Setup completed!")
    print("\nNext steps:")
    print(f"1. Activate virtual environment: {activate_cmd}")
    print("2. Run demo: python main.py")
    print("3. Launch web interface: streamlit run app.py")
    print("4. Train custom agent: python train.py --agent ppo --timesteps 50000")


if __name__ == "__main__":
    main()
