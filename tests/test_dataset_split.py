from src.prepare_dataset import split_records,group_key

def test_groups_and_reproducibility():
    records = [{'file':f'frame-{i}.jpg'} for i in range(20)]
    records += [{'file':f'2023-06-05-frame-{i}.jpg'} for i in range(5)]
    a=split_records(records,42)
    assert a==split_records(records,42)
    assert all(a.values())
    sets=[{group_key(r['file']) for r in rows} for rows in a.values()]
    assert not sets[0]&sets[1] and not sets[0]&sets[2] and not sets[1]&sets[2]
    assert sum(map(len,a.values()))==len(records)
