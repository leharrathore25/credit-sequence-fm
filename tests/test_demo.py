import numpy as np

from creditfm.demo import decile_default_rates, disagreement_grid, percentile_rank, prefix_arrays
from creditfm.sequences import MAX_LEN
from test_sequences_model import build


def test_prefix_keeps_oldest_months_left_padded():
    df, y, split, prep, arrays = build(n=200)
    rows = np.arange(30)
    lengths = arrays["valid"][rows].sum(1)
    for k in (1, 3, 13):
        a = prefix_arrays(arrays, rows, k)
        assert np.array_equal(a["valid"].sum(1), np.minimum(lengths, k))
        assert a["valid"][:, -1].all()
        for i, r in enumerate(rows):
            n, keep = lengths[i], min(lengths[i], k)
            # the first real month is unchanged, and lands at the start of the kept window
            assert np.array_equal(a["num"][i, MAX_LEN - keep], arrays["num"][r, MAX_LEN - n])
            assert not a["valid"][i, : MAX_LEN - keep].any()
    full = prefix_arrays(arrays, rows, MAX_LEN)
    assert np.array_equal(full["num"], arrays["num"][rows])


def test_percentiles_grid_and_deciles():
    rng = np.random.default_rng(0)
    p = rng.random(1000)
    r = percentile_rank(p)
    assert r.min() == 0 and r.max() == 100 and np.argmax(r) == np.argmax(p)
    y = (rng.random(1000) < p).astype(int)
    g = disagreement_grid(y, r, r)
    assert sum(map(sum, g["count"])) == 1000
    assert all(g["count"][i][j] == 0 for i in range(10) for j in range(10) if i != j)
    dec = decile_default_rates(y, p)
    assert len(dec) == 10 and dec[-1] > dec[0]
