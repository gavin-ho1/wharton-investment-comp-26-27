import ast
import hashlib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVED = HERE.parent / 'raw_geometry_sizing' / 'upload'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_rebuild_matches_the_committed_project():
    before = {p.name: digest(p) for p in [*(HERE / 'upload').glob('*.py'), HERE / 'final_backtest.zip']}
    subprocess.run([sys.executable, str(HERE / 'build.py')], check=True, capture_output=True)
    after = {p.name: digest(p) for p in [*(HERE / 'upload').glob('*.py'), HERE / 'final_backtest.zip']}
    assert before == after


def test_strategy_files_are_identical_to_the_archived_project():
    archived = {p.name for p in ARCHIVED.glob('*.py')}
    assert archived == {p.name for p in (HERE / 'upload').glob('*.py')}
    for name in archived - {'main.py'}:
        assert digest(ARCHIVED / name) == digest(HERE / 'upload' / name), name


def test_main_only_adds_output_overrides():
    public = ast.parse((HERE / 'upload' / 'main.py').read_text())
    archived = ast.parse((ARCHIVED / 'main.py').read_text())
    cls = next(n for n in public.body if isinstance(n, ast.ClassDef) and n.name == 'GlanceHistoricalStrategy')
    added = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)} - {
        n.name for n in next(n for n in archived.body if isinstance(n, ast.ClassDef)
                             and n.name == 'GlanceHistoricalStrategy').body if isinstance(n, ast.FunctionDef)}
    assert added == {'log', 'debug', 'set_runtime_statistic', 'plot'}
    cls.body = [n for n in cls.body if not (isinstance(n, ast.FunctionDef) and n.name in added)
                and not (isinstance(n, ast.Assign) and n.targets[0].id.startswith('PUBLIC_'))]
    assert ast.dump(public) == ast.dump(archived)
