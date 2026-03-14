#!/usr/bin/env python3
"""
Setup Script for Face Recognition Web Application
Run this script to verify installation and setup
"""

import sys
import subprocess
import importlib


def check_python_version():
    """Check if Python version is 3.8+"""
    print("\n" + "="*60)
    print("Checking Python Version")
    print("="*60)
    
    version = sys.version_info
    print(f"Python {version.major}.{version.minor}.{version.micro} detected")
    
    if version.major >= 3 and version.minor >= 8:
        print("✓ Python version is compatible")
        return True
    else:
        print("✗ Python 3.8+ is required")
        return False


def check_dependencies():
    """Check if all required packages are installed"""
    print("\n" + "="*60)
    print("Checking Required Packages")
    print("="*60)
    
    required_packages = [
        'streamlit',
        'sklearn',
        'numpy',
        'scipy',
        'cv2',
        'PIL',
        'matplotlib',
        'seaborn'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            importlib.import_module(package)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} - NOT INSTALLED")
            missing_packages.append(package)
    
    return missing_packages


def install_dependencies():
    """Install missing dependencies"""
    print("\n" + "="*60)
    print("Installing Dependencies")
    print("="*60)
    
    try:
        print("Running: pip install -r requirements.txt")
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print("✓ Successfully installed all dependencies")
            return True
        else:
            print("✗ Error installing dependencies:")
            print(result.stderr)
            return False
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def test_imports():
    """Test if all modules can be imported"""
    print("\n" + "="*60)
    print("Testing Module Imports")
    print("="*60)
    
    modules_to_test = [
        ('feature_extraction', 'FaceRecognitionModel'),
        ('config', 'DEFAULT_N_PEOPLE'),
        ('utils', 'save_model'),
    ]
    
    all_ok = True
    
    for module_name, class_name in modules_to_test:
        try:
            module = importlib.import_module(module_name)
            if hasattr(module, class_name):
                print(f"✓ {module_name}.{class_name}")
            else:
                print(f"✗ {module_name}.{class_name} not found")
                all_ok = False
        except ImportError as e:
            print(f"✗ {module_name}: {e}")
            all_ok = False
    
    return all_ok


def create_directories():
    """Create necessary directories"""
    print("\n" + "="*60)
    print("Creating Directories")
    print("="*60)
    
    directories = [
        './lfw_data',
        './uploads',
        './debug_output'
    ]
    
    import os
    
    for directory in directories:
        try:
            os.makedirs(directory, exist_ok=True)
            print(f"✓ {directory}")
        except Exception as e:
            print(f"✗ {directory}: {e}")
    
    return True


def verify_project_structure():
    """Verify all necessary project files exist"""
    print("\n" + "="*60)
    print("Verifying Project Structure")
    print("="*60)
    
    import os
    
    required_files = [
        'app.py',
        'feature_extraction.py',
        'config.py',
        'utils.py',
        'test_script.py',
        'requirements.txt',
        'README.md'
    ]
    
    all_exist = True
    
    for file in required_files:
        if os.path.exists(file):
            print(f"✓ {file}")
        else:
            print(f"✗ {file} - NOT FOUND")
            all_exist = False
    
    return all_exist


def main():
    """Run all setup checks"""
    print("\n")
    print("╔" + "="*58 + "╗")
    print("║" + " "*58 + "║")
    print("║" + "  Face Recognition Application - Setup Verification  ".center(58) + "║")
    print("║" + " "*58 + "║")
    print("╚" + "="*58 + "╝")
    
    # Check Python version
    if not check_python_version():
        print("\n✗ Setup failed: Python version incompatible")
        sys.exit(1)
    
    # Verify project structure
    if not verify_project_structure():
        print("\n✗ Setup failed: Missing project files")
        sys.exit(1)
    
    # Check dependencies
    missing = check_dependencies()
    
    if missing:
        print(f"\n✗ Missing {len(missing)} package(s): {', '.join(missing)}")
        response = input("\nWould you like to install them now? (y/n): ")
        
        if response.lower() == 'y':
            if not install_dependencies():
                print("\n✗ Setup failed: Could not install dependencies")
                sys.exit(1)
        else:
            print("\n⚠ Some packages are missing. Please run:")
            print("  pip install -r requirements.txt")
            sys.exit(1)
    
    # Test imports
    if not test_imports():
        print("\n⚠ Some module imports failed. System may not work correctly.")
    
    # Create directories
    create_directories()
    
    # Success message
    print("\n" + "="*60)
    print("✓ SETUP COMPLETE - READY TO USE")
    print("="*60)
    
    print("""
To start the application, run:

    streamlit run app.py

The web interface will open at http://localhost:8501

For more information, see README.md
For quick start guide, run: python QUICKSTART.py
For testing without web interface, run: python test_script.py
    """)


if __name__ == "__main__":
    main()
