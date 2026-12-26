import numpy as np

from futatsuzuka import stairs


def test_every_step_is_low_enough_to_climb_and_the_flight_meets_both_landings():
    nodes = np.array([[0.0, 10.0, 0.0], [0.0, 10.0, -2.0], [0.0, 11.5, -5.5], [0.0, 11.5, -7.0]])
    made = stairs.stairs(nodes, 2.7)
    tops = np.unique([part[0][:, 1].max().round(3) for part in made["walk_plain"]])
    assert tops[0] == 10.0 and tops[-1] == 11.5
    assert np.diff(tops).max() < 0.19
    rail = np.concatenate([part[0] for part in made["beam_white"]])
    assert np.abs(rail[:, 0]).min() > 1.3
    assert rail[:, 1].max() > 12.3
    assert len(made["gas_yellow"]) == 2
