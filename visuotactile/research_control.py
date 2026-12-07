"""Persistent cancellation for retired research methods; no process side effects."""
import json
from .dual_data import ROOT

def require_method_enabled(method):
    file=ROOT/'configs/research_cancellation.json'
    if file.exists() and method in json.loads(file.read_text()).get('cancelled_methods',[]):
        raise RuntimeError(f'{method} explicitly cancelled by user; training, evaluation and collection prohibited')
