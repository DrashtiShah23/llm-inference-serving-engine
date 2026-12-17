import pytest

from servingengine._blocks import BlockManager


def test_block_manager_reuse_and_eviction():
    m = BlockManager(2, 2)
    a = m.allocate()
    h = m.seal(a, 0, [1, 2])
    m.release(a)
    assert m.match_prefix([1, 2, 3]) == [a] and m.ref_count(a) == 1
    assert m.match_prefix([1, 2]) == []          # one token must be left to run
    m.release(a)
    with pytest.raises(Exception):
        m.release(a)
    assert m.allocate() != a and m.allocate() == a  # the oldest free block goes first
    assert m.allocate() == -1
    assert m.match_prefix([1, 2, 3]) == [] and h != 0
