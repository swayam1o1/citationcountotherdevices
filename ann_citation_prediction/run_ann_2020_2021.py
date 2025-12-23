"""
ANN Hyperparameter Search with 2020 & 2021 citations only (12 features)
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import sys
from pathlib import Path

# Import the template script
sys.path.insert(0, str(Path(__file__).parent.parent / 'mlp_citation_prediction'))

# Override feature years BEFORE importing anything else
import importlib.util
spec = importlib.util.spec_from_file_location("hyperparameter_search", 
    Path(__file__).parent.parent / 'mlp_citation_prediction' / 'hyperparameter_search.py')
hyper_module = importlib.util.module_from_spec(spec)

# Modify the loader to use only 2020 and 2021
from src.data.dataset_loader import CitationDatasetLoader as OrigLoader

class CustomLoader(OrigLoader):
    def __init__(self, *args, **kwargs):
        kwargs['feature_years'] = [2020, 2021]
        super().__init__(*args, **kwargs)

# Replace the loader in the module
sys.modules['src.data'].CitationDatasetLoader = CustomLoader
from src.data import *
sys.modules['src.data'].CitationDatasetLoader = CustomLoader

# Set results directory
RESULTS_DIR = Path(__file__).parent / 'results_2020_2021'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Now execute the main hyperparameter search
spec.loader.exec_module(hyper_module)

# Override results directory in the module
hyper_module.RESULTS_DIR = RESULTS_DIR
hyper_module.logger.info("=" * 80)
hyper_module.logger.info("ANN SEARCH: 2020 & 2021 ONLY (12 features)")
hyper_module.logger.info("=" * 80)

# Run main
if __name__ == '__main__':
    hyper_module.main()
