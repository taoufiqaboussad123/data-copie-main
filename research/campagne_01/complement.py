from .validation import sys,main
from runpy import run_module
sys.argv=['distribution','2025']
run_module('research.campagne_01.distribution',run_name='__main__')
for mode in ['deux','moteur','prix']:
    sys.argv=['validation',mode,'2025']
    main()
