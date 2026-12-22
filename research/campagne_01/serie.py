from .validation import main,sys
for protocol in ('hybride','42','seller'):
    for mode in ('prix','moteur','deux'):
        sys.argv=['validation',mode,protocol]
        main()
