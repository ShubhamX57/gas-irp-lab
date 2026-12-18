from gas_irp_lab.seeding import make_rng, spawn_seeds


def test_same_seed_gives_same_numbers():
    a = make_rng(7).random(5)
    b = make_rng(7).random(5)
    assert (a == b).all()


def test_different_seeds_differ():
    assert (make_rng(1).random(5) != make_rng(2).random(5)).any()


def test_spawn_seeds_is_reproducible_and_distinct():
    s1 = spawn_seeds(42, 20)
    s2 = spawn_seeds(42, 20)
    assert s1 == s2
    assert len(set(s1)) == 20
