# P93 — pooled conditional CDF + auxiliary expert

From the root of the user's repository, extract the folder P93 and run:

    uv run python P93/p93_run.py --root . --output research/campagne_p93 --predict

The script expects the unchanged official data/train.csv, data/test.csv, data/sample_submission.csv and the 10 P83-quater-reprise fold archives, plus research/submission12/run1.npz if --predict is enabled.

Dependencies: Python, numpy, pandas, scipy, scikit-learn. No external data, internet, LightGBM, CatBoost, or retraining of S11/T3/T4 is required. Do not use synthetic cache files. The optional --cache path is only for the trusted output of this exact feature implementation on the official train/archive. Without --cache the script builds a fresh cache inside the new output folder. This can take several minutes on CPU.

The output folder must not exist. Running without --predict produces OOF, per-seed and per-fold results only. With --predict, a local candidate is generated only if each seed gains >=0.025 MAE against P92, its conditional bootstrap lower bound is positive, and at least 4/5 folds improve. No Kaggle submission is made. 

P93 = 75% median of pooled CDF + 25% auxiliary HGB distributional median blend. This is an exploratory selection made after testing on the same 5,000 labeled rows, not independent confirmation. The test prediction averages ten calibration models trained on the archived full external folds; the spatial features use all 5,000 training rows, versus 4,000 in validation.
