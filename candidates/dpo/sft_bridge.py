"""Import the original SFT formatting/inference; never substitute a reranker."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'candidates/sft'))
sys.path.insert(0,str(ROOT/'scoring/teacher_forcing'))


def default_adapter():
    return ROOT/'models/sft_final'


def require_sft_final(path):
    import json
    from prediction_store import adapter_fingerprint
    expected=json.loads((ROOT/'candidates/dpo/source_identity.json').read_text())['expected_sft_final_adapter_fingerprint']
    actual=adapter_fingerprint(path)
    if actual!=expected:raise ValueError('Adapter is not the registered SFT Final checkpoint')
    return actual
