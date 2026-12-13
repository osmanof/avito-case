"""Restore pinned final-inference model assets from Hugging Face."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def matches(path, record):
    if not path.is_file() or path.stat().st_size != record['bytes']:
        return False
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest() == record['sha256']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true',
                        help='Check local files without network access or downloads')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'models_manifest.json').read_text())
    missing = []
    for record in manifest['files']:
        relative = Path(record['path'])
        if relative.is_absolute() or '..' in relative.parts or relative.parts[0] != 'models':
            raise ValueError(f'Invalid model path: {relative}')
        if not matches(ROOT / relative, record):
            missing.append(record)
    total = len(manifest['files'])
    print(f'Validated {total - len(missing)}/{total} files by SHA256.', flush=True)
    if not missing:
        print('All models are ready. No network access needed.')
        return
    if args.verify_only:
        for record in missing:
            print(f"Missing or checksum mismatch: {record['path']}")
        raise SystemExit(1)
    from huggingface_hub import hf_hub_download
    size = sum(record['bytes'] for record in missing)
    print(f'Downloading {len(missing)} files ({size / 1e9:.2f} GB).', flush=True)
    for record in missing:
        print(record['path'], flush=True)
        hf_hub_download(
            repo_id=manifest['repo_id'],
            revision=manifest['revision'],
            filename=record['path'],
            local_dir=ROOT,
            force_download=True,
        )
        if not matches(ROOT / record['path'], record):
            raise RuntimeError(f"SHA256 verification failed: {record['path']}")
    print('All models downloaded and verified.')


if __name__ == '__main__':
    main()
