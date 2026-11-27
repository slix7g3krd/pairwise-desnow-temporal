import pytest
import imaging.desnow as mod

CASES = [
    ("snow_white_object_split", (1,)),
    ("texture_preserve_desnow", (1,)),
    ("layered_parallax_align", (1,)),
    ("motion_reproject_accum", (1,)),
    ("desnow_block_consistent", (1,)),
    ("cache_key_exposure", (1,)),
    ("load_snow_image", (1,)),
    ("detect_snow", (1,)),
    ("remove_snow", (1,)),
    ("present_desnow", (1,)),
    ("validate_desnow", (1,)),
    ("metrics_desnow", (1,)),
    ("audit_desnow", (1,)),
    ("fallback_desnow", (1,)),
    ("determinism_desnow", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
