"""Regression checks for the package boundary and moved artifact paths."""
import json
import os
import subprocess
import sys

from music_separation.paths import CONFIG_PATH, EXP22_DIR, PACKAGE_ROOT, REPO_ROOT


def test_imports_are_independent_of_experiment_code_and_working_directory(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(PACKAGE_ROOT.parent))
    probe = '''
import importlib, json, pathlib, pkgutil, sys
import music_separation
before = sys.path.copy()
for spec in pkgutil.walk_packages(music_separation.__path__, music_separation.__name__ + '.'):
    importlib.import_module(spec.name)
assert sys.path == before
loaded = [str(pathlib.Path(m.__file__).resolve()) for m in sys.modules.copy().values()
          if getattr(m, '__file__', None)]
assert not any('experiments' in pathlib.Path(p).parts or 'archive' in pathlib.Path(p).parts for p in loaded)
from music_separation.training.trainer import bind
cfg, roster = bind()
assert cfg['expected_model_parameters'] == 31716740
assert len(roster['development']) == 16
import infer
assert callable(infer.main)
print('ok')
'''
    env['PYTHONPATH'] += os.pathsep + str(REPO_ROOT)
    result = subprocess.run([sys.executable, '-X', 'utf8', '-c', probe], cwd=tmp_path,
                            env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'ok'


def test_current_config_preserves_the_release_recipe():
    assert json.loads(CONFIG_PATH.read_text()) == json.loads(
        (EXP22_DIR / 'config_exp22.json').read_text())


def test_training_provenance_hashes_active_sources():
    from music_separation.training.trainer import DEFAULT_RUN_DIR, bind, provenance
    from music_separation.training.checkpoints import file_hash
    cfg, _ = bind()
    record = provenance(cfg, {}, {'test': True}, 'test')
    files = record['files_sha256']
    source = PACKAGE_ROOT / 'models/bs_roformer.py'
    assert files[source.relative_to(REPO_ROOT).as_posix()] == file_hash(source)
    assert len([name for name in files if name.startswith('src/')]) == len(list(PACKAGE_ROOT.rglob('*.py')))
    assert not any(name.startswith('experiments/') and name.endswith('.py') for name in files)
    assert DEFAULT_RUN_DIR.is_relative_to(REPO_ROOT / 'outputs')


def test_root_entry_points_work_outside_checkout(tmp_path):
    env = dict(os.environ, PYTHONIOENCODING='cp1251') if sys.platform == 'win32' else dict(os.environ)
    for script in ('infer.py', 'train.py', 'evaluate.py'):
        result = subprocess.run([sys.executable, str(REPO_ROOT / script), '--help'],
                                cwd=tmp_path, env=env, capture_output=True, encoding='utf-8', timeout=60)
        assert result.returncode == 0, result.stderr
        assert 'usage:' in result.stdout
