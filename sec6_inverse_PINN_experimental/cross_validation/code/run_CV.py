"""Step 2 driver: 5-fold cross-validation by test. Restartable: finished folds are skipped, an interrupted inverse
PINN run resumes from its checkpoint.
usage: python run_CV.py [n_parallel]      (default 1; e.g. 5 = all folds at once on a 14-core machine)"""
import os, sys, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    npar = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    py = sys.executable
    subprocess.run([py, os.path.join(HERE, "cv_setup.py")], check=True)            # folds + Shah & London NR reference
    env = dict(os.environ, TORCH_THREADS=str(max(1, (os.cpu_count() or 2) // npar)))
    folds = list(range(5))
    for s in range(0, 5, npar):
        procs = [subprocess.Popen([py, os.path.join(HERE, "cv_fold.py"), str(k)], env=env) for k in folds[s:s + npar]]
        for p in procs:
            p.wait()
    subprocess.run([py, os.path.join(HERE, "cv_figs.py")], check=True)              # figures + CV_results.xlsx
