"""Deterministic fit schedules must survive partial checkpoint resumes."""
from pathlib import Path
import runpy
import pytest
ROOT=Path(__file__).resolve().parents[1]


def schedule():
    return runpy.run_path(str(ROOT/'research/joint_forecast_tools/validate.py'),run_name='audit_import')['deterministic_fit_anchors']


def test_calendar_and_eligibility_fit_anchors_survive_checkpoint_gaps():
    fn=schedule();names=[['A'],['A'],['A','B'],['A','B'],['A','B'],['A','B'],['A','B'],['A','B']]
    plan=fn(names,3)
    assert plan==[0,0,2,3,3,3,6,6]
    for missing in [1,4,5,7]:
        assert plan[missing]<missing
        assert names[plan[missing]]==names[missing]


def test_future_eligibility_cannot_change_past_fit_schedule():
    fn=schedule();names=[['A'] for _ in range(8)];changed=names[:5]+[['A','B'] for _ in range(3)]
    assert fn(names,3)[:5]==fn(changed,3)[:5]
    with pytest.raises(ValueError):fn(names,0)
