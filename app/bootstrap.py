"""Install Humaniser's local dependencies and models, then launch it."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent
VENV = ROOT / '.venv'
PYTHON = VENV / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
REPOS = {
    'desklib': ('desklib/ai-text-detector-academic-v1.01', 'fe9b4da50ee2cca5c877d607640681609170e363'),
    'tropa': ('wasitaigeneratedcom/tropa-mini-ai-text-detector', '10fecd0856ed65ddfe92b88416b0a1e1350d8fb8'),
}


def download():
    from huggingface_hub import snapshot_download
    for key, (model, rev) in REPOS.items():
        dest = ROOT / 'models' / key
        if not (dest / 'model.safetensors').is_file():
            print(f'Downloading {model}…', flush=True)
            snapshot_download(repo_id=model, revision=rev, local_dir=dest,
                              allow_patterns=['*.json', '*.safetensors', 'spm.model', 'NOTICE', 'README.md'])


def run(*args):
    subprocess.run([str(arg) for arg in args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', action='store_true', help=argparse.SUPPRESS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--setup-only', action='store_true')
    group.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    if args.models:
        download()
        return
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        parser.exit(2, 'Use Python 3.11–3.13 (3.12 recommended).\n')
    try:
        if not PYTHON.exists():
            print('Setting up the local Python environment…', flush=True)
            venv.EnvBuilder(with_pip=True).create(VENV)
        marker = VENV / '.humaniser-dependencies-v1'
        if not marker.exists() and not VENV.is_symlink():
            opts = ['--index-url', 'https://download.pytorch.org/whl/cpu'] if sys.platform != 'darwin' else []
            run(PYTHON, '-m', 'pip', 'install', 'torch==2.8.0', *opts)
            run(PYTHON, '-m', 'pip', 'install', '-r', ROOT / 'requirements.txt')
            marker.touch()
        if not all((ROOT / 'models' / key / 'model.safetensors').is_file() for key in REPOS):
            run(PYTHON, '-B', ROOT / 'bootstrap.py', '--models')
        if args.setup_only:
            print('Detector setup complete. The rewrite model is installed separately with Ollama.')
        else:
            run(PYTHON, '-B', ROOT / 'ai_detect_web.py', *([] if args.no_browser else ['--open']))
    except (OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'Humaniser could not start: {exc}\n')
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
