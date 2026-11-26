from src.validate_labels import parse_labels

def test_valid_and_empty():
    assert parse_labels('',11) == ([],[])
    boxes,errors = parse_labels('10 0.5 0.5 0.2 0.4',11)
    assert len(boxes)==1 and not errors

def test_invalid_labels():
    for line in ['11 0.5 0.5 .1 .1','0 nan .5 .1 .1','0 .1 .5 .8 .2','0 .5 .5 0 .1','0 .5 .5 .1','1.2 .5 .5 .1 .1']:
        boxes,errors = parse_labels(line,11)
        assert errors and not boxes
