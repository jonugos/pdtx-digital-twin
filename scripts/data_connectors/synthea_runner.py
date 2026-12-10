"""Helper to clone and run Synthea for synthetic data generation.

This wrapper attempts to clone the Synthea repo (if missing) and run the bundled run script.
Java (OpenJDK) is required for local runs. See Synthea README for advanced options.

Usage:
  python synthea_runner.py --patients 100 --out ./synthea_output
"""
import argparse
import os
import subprocess
import shutil

REPO = 'https://github.com/synthetichealth/synthea.git'
LOCAL_DIR = os.path.join(os.path.dirname(__file__), '..', 'synthea')


def ensure_repo():
    if not os.path.exists(LOCAL_DIR):
        print('Cloning Synthea...')
        subprocess.check_call(['git', 'clone', REPO, LOCAL_DIR])
    else:
        print('Synthea repository exists; pulling latest...')
        subprocess.check_call(['git', '-C', LOCAL_DIR, 'pull'])


def run_synthea(patients: int, outdir: str):
    run_script = os.path.join(LOCAL_DIR, 'run_synthea')
    if os.name == 'nt':
        run_script = os.path.join(LOCAL_DIR, 'run_synthea.bat')
    if not os.path.exists(run_script):
        raise SystemExit('Synthea run script not found; please check the repo layout')
    cmd = [run_script, '-p', str(patients), '-o', outdir]
    print('Running:', ' '.join(cmd))
    subprocess.check_call(cmd, cwd=LOCAL_DIR)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--patients', type=int, default=100)
    p.add_argument('--out', default='./synthea_output')
    p.add_argument('--clone-only', action='store_true')
    args = p.parse_args()

    ensure_repo()
    if not args.clone_only:
        os.makedirs(args.out, exist_ok=True)
        run_synthea(args.patients, args.out)
        print('Synthea run complete; output in', args.out)


if __name__ == '__main__':
    main()
