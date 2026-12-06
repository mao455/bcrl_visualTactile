import importlib.util
from pathlib import Path
import pytest

p=Path(__file__).resolve().with_name('final_compute_shared06.py')
s=importlib.util.spec_from_file_location('compute06',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)


def test_overlapping_intervals_do_not_double_count():
    result=m.union([[5,9],[1,7],[10,12],[12,13],[2,3]])
    assert result==dict(intervals=[[1,9],[10,13]],seconds=11)


@pytest.mark.parametrize('interval',[[2,1],[False,3],[0,float('nan')]])
def test_invalid_intervals_rejected(interval):
    with pytest.raises(ValueError):m.union([interval])
