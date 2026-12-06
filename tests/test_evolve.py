from src.evolve import build_pset, inputs_for

def test_pset_inputs_match_input_list():
    for kind in ["basic", "extended"]:
        ps = build_pset(kind)
        assert ps.arguments == inputs_for(kind)

def test_extended_pset_adds_operators():
    assert len(build_pset("extended").primitives[build_pset("extended").ret]) > \
           len(build_pset("basic").primitives[build_pset("basic").ret])