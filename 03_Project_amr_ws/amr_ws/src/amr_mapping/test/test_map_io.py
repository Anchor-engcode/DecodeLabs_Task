import numpy as np

from amr_mapping.map_io import load_map, save_map


def test_round_trip(tmp_path):
    values = np.full((20, 30), -1, dtype=np.int8)
    values[2:5, 3:9] = 0        # free block near min-y rows
    values[10, 10] = 100        # single wall cell
    pgm, yml = save_map(values, 0.05, -1.5, -2.5, str(tmp_path), "unit")
    loaded, res, ox, oy = load_map(yml)
    assert loaded.shape == values.shape
    assert res == 0.05 and ox == -1.5 and oy == -2.5
    assert np.array_equal(loaded, values)


def test_yaml_references_relative_pgm(tmp_path):
    values = np.zeros((4, 4), dtype=np.int8)
    _, yml = save_map(values, 0.1, 0.0, 0.0, str(tmp_path), "rel")
    import yaml as pyyaml
    meta = pyyaml.safe_load(open(yml))
    assert meta["image"] == "rel.pgm"
    assert meta["mode"] == "trinary"
