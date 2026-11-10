"""Verify committed reproduction inputs without network access or third-party packages."""
import hashlib
import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parent
manifest_path = PACKAGE / 'reproducibility/input_manifest.json'
manifest = json.loads(manifest_path.read_text())
required = {'schema_version', 'files'}
if set(manifest) != required:
    raise ValueError(f'Manifest keys: missing={required-set(manifest)}, unknown={set(manifest)-required}')
if manifest['schema_version'] != 1:
    raise ValueError('Unsupported schema_version')
print('MANIFEST SOURCE', manifest_path, flush=True)
print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)
for relative, expected in manifest['files'].items():
    if set(expected) != {'sha256', 'bytes'}:
        raise ValueError(f'Invalid keys for {relative}: {set(expected)}')
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f'Input path escapes repository: {relative}')
    if not path.is_file():
        raise FileNotFoundError(f'Missing frozen input: {relative}')
    raw = path.read_bytes()
    if len(raw) != expected['bytes'] or hashlib.sha256(raw).hexdigest() != expected['sha256']:
        raise ValueError(f'Frozen input changed: {relative}')
print(f"VERIFIED {len(manifest['files'])} frozen input/source/config/environment files; no downloads performed.")
