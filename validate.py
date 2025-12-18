#!/usr/bin/env python3
"""
Pre-flight validation script
Checks all prerequisites before running the main pipeline
"""

import sys
import os
from pathlib import Path
import subprocess

# ANSI color codes
GREEN = '\033[92m'
RED = '\033[91m'
YELLOW = '\033[93m'
BLUE = '\033[94m'
RESET = '\033[0m'

def print_header(text):
    print(f"\n{BLUE}{'='*70}{RESET}")
    print(f"{BLUE}{text:^70}{RESET}")
    print(f"{BLUE}{'='*70}{RESET}\n")

def print_check(passed, message):
    if passed:
        print(f"{GREEN}✓{RESET} {message}")
        return True
    else:
        print(f"{RED}✗{RESET} {message}")
        return False

def print_warning(message):
    print(f"{YELLOW}⚠{RESET} {message}")

def check_python_version():
    """Check if Python version is 3.8+"""
    version = sys.version_info
    passed = version.major == 3 and version.minor >= 8
    print_check(passed, f"Python version: {version.major}.{version.minor}.{version.micro}")
    if not passed:
        print(f"  {RED}Required: Python 3.8 or higher{RESET}")
    return passed

def check_virtual_environment():
    """Check if running in virtual environment"""
    in_venv = hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix)
    print_check(in_venv, "Virtual environment active")
    if not in_venv:
        print_warning("  Recommended: Activate virtual environment")
        print(f"  Run: source venv/bin/activate")
    return True  # Not critical

def check_dependencies():
    """Check if required Python packages are installed"""
    required = [
        'pandas',
        'numpy',
        'openpyxl',
        'PyPDF2',
        'nltk',
        'sklearn',
        'requests'
    ]
    
    all_installed = True
    for package in required:
        try:
            if package == 'sklearn':
                __import__('sklearn')
            else:
                __import__(package)
            print_check(True, f"Package installed: {package}")
        except ImportError:
            print_check(False, f"Package missing: {package}")
            all_installed = False
    
    if not all_installed:
        print(f"\n  {YELLOW}Fix: pip install -r requirements.txt{RESET}")
    
    return all_installed

def check_nltk_data():
    """Check if NLTK data is downloaded"""
    try:
        import nltk
        all_present = True
        
        try:
            nltk.data.find('corpora/stopwords')
            print_check(True, "NLTK stopwords downloaded")
        except LookupError:
            print_check(False, "NLTK stopwords missing")
            all_present = False
        
        try:
            nltk.data.find('tokenizers/punkt')
            print_check(True, "NLTK punkt downloaded")
        except LookupError:
            print_check(False, "NLTK punkt missing")
            all_present = False
        
        if not all_present:
            print(f"\n  {YELLOW}Fix: python -c \"import nltk; nltk.download('stopwords'); nltk.download('punkt')\"{RESET}")
        
        return all_present
    except ImportError:
        print_check(False, "NLTK not installed")
        return False

def check_ollama():
    """Check if Ollama is installed and running"""
    try:
        result = subprocess.run(['ollama', 'list'], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            print_check(True, "Ollama is installed and running")
            
            # Check for LLaMA model
            if 'llama-3.2' in result.stdout.lower() or 'llama3.2' in result.stdout.lower():
                print_check(True, "LLaMA 3.2 model found")
                return True
            else:
                print_check(False, "LLaMA 3.2 model not found")
                print(f"  {YELLOW}Available models:{RESET}")
                for line in result.stdout.split('\n')[1:4]:
                    if line.strip():
                        print(f"    {line}")
                print(f"\n  {YELLOW}Fix: ollama pull llama-3.2-3b-instruct{RESET}")
                return False
        else:
            print_check(False, "Ollama not responding")
            print(f"  {YELLOW}Fix: ollama serve{RESET}")
            return False
    except FileNotFoundError:
        print_check(False, "Ollama not installed")
        print(f"  {YELLOW}Fix: brew install ollama{RESET}")
        return False
    except subprocess.TimeoutExpired:
        print_check(False, "Ollama not responding (timeout)")
        print(f"  {YELLOW}Fix: ollama serve{RESET}")
        return False
    except Exception as e:
        print_check(False, f"Error checking Ollama: {e}")
        return False

def check_data_files():
    """Check if required data files exist"""
    # Import config to get paths
    try:
        from src.config import CITATIONS_FILE, RAW_PAPERS_DIR
        
        # Check Excel file
        excel_exists = Path(CITATIONS_FILE).exists()
        print_check(excel_exists, f"Citations Excel file: {CITATIONS_FILE}")
        if not excel_exists:
            print(f"  {RED}File not found!{RESET}")
        
        # Check papers directory
        dir_exists = Path(RAW_PAPERS_DIR).exists()
        print_check(dir_exists, f"Papers directory: {RAW_PAPERS_DIR}")
        
        if dir_exists:
            # Count papers
            pdf_count = len(list(Path(RAW_PAPERS_DIR).glob('*.pdf')))
            txt_count = len(list(Path(RAW_PAPERS_DIR).glob('*.txt')))
            total = pdf_count + txt_count
            
            if total > 0:
                print(f"  {GREEN}Found {total} papers ({pdf_count} PDF, {txt_count} TXT){RESET}")
            else:
                print_warning(f"  No PDF or TXT files found in directory")
                return False
        else:
            print(f"  {RED}Directory not found!{RESET}")
            return False
        
        return excel_exists and dir_exists and total > 0
    
    except ImportError:
        print_check(False, "Cannot import src.config")
        return False
    except Exception as e:
        print_check(False, f"Error checking data files: {e}")
        return False

def check_directories():
    """Check if required directories exist"""
    dirs = ['src', 'outputs', 'logs', 'data']
    all_exist = True
    
    for dir_name in dirs:
        dir_path = Path(dir_name)
        exists = dir_path.exists()
        print_check(exists, f"Directory exists: {dir_name}/")
        if not exists:
            all_exist = False
    
    return all_exist

def check_modules():
    """Check if all source modules can be imported"""
    modules = [
        'src.config',
        'src.utils',
        'src.data_loader',
        'src.text_extraction',
        'src.topic_extraction',
        'src.preprocessing',
        'src.similarity.tfidf',
        'src.similarity.jaccard'
    ]
    
    all_importable = True
    for module in modules:
        try:
            __import__(module)
            print_check(True, f"Module imports: {module}")
        except Exception as e:
            print_check(False, f"Module import error: {module}")
            print(f"  {RED}{str(e)}{RESET}")
            all_importable = False
    
    return all_importable

def check_disk_space():
    """Check available disk space"""
    try:
        import shutil
        stat = shutil.disk_usage('.')
        free_gb = stat.free / (1024**3)
        
        passed = free_gb > 1.0
        print_check(passed, f"Disk space available: {free_gb:.2f} GB")
        
        if not passed:
            print_warning("  Pipeline may fail with insufficient disk space")
        
        return passed
    except Exception as e:
        print_warning(f"Could not check disk space: {e}")
        return True

def main():
    """Run all validation checks"""
    print_header("CITATION ANALYSIS PIPELINE - PRE-FLIGHT CHECK")
    
    results = {}
    
    # System checks
    print(f"\n{BLUE}System Requirements{RESET}")
    print("-" * 70)
    results['python'] = check_python_version()
    results['venv'] = check_virtual_environment()
    results['disk'] = check_disk_space()
    
    # Python dependencies
    print(f"\n{BLUE}Python Dependencies{RESET}")
    print("-" * 70)
    results['packages'] = check_dependencies()
    results['nltk'] = check_nltk_data()
    
    # External services
    print(f"\n{BLUE}External Services{RESET}")
    print("-" * 70)
    results['ollama'] = check_ollama()
    
    # Project structure
    print(f"\n{BLUE}Project Structure{RESET}")
    print("-" * 70)
    results['directories'] = check_directories()
    results['modules'] = check_modules()
    
    # Data files
    print(f"\n{BLUE}Data Files{RESET}")
    print("-" * 70)
    results['data'] = check_data_files()
    
    # Summary
    print_header("VALIDATION SUMMARY")
    
    critical_checks = ['python', 'packages', 'ollama', 'directories', 'modules', 'data']
    critical_passed = all(results.get(check, False) for check in critical_checks)
    
    optional_checks = ['venv', 'nltk', 'disk']
    optional_passed = all(results.get(check, False) for check in optional_checks)
    
    total_checks = len(results)
    passed_checks = sum(1 for v in results.values() if v)
    
    print(f"Checks passed: {passed_checks}/{total_checks}")
    print()
    
    if critical_passed and optional_passed:
        print(f"{GREEN}✓ ALL CHECKS PASSED{RESET}")
        print(f"\n{GREEN}Ready to run: python main.py{RESET}\n")
        return 0
    elif critical_passed:
        print(f"{YELLOW}⚠ CRITICAL CHECKS PASSED (with warnings){RESET}")
        print(f"\n{YELLOW}You can proceed with: python main.py{RESET}")
        print(f"{YELLOW}But address warnings for best results{RESET}\n")
        return 0
    else:
        print(f"{RED}✗ VALIDATION FAILED{RESET}")
        print(f"\n{RED}Fix the errors above before running pipeline{RESET}\n")
        return 1

if __name__ == "__main__":
    sys.exit(main())
