import sqlite3
import json
from pathlib import Path
from PIL import Image
import pytest
from src.export_editor import export_editor

def test_incomplete_is_explicit_and_zero_boxes_export(tmp_path):
    editor=tmp_path/'editor'
    for name in ('original','tram-boxes','photos'):
        (editor/name).mkdir(parents=True)
    (editor/'original/classes.txt').write_text('car\n',encoding='utf8')
    for name in ('a.png','b.png'):
        Image.new('RGB',(20,20)).save(editor/'photos'/name)
    db=sqlite3.connect(editor/'tram-boxes/review.sqlite3')
    db.execute('CREATE TABLE frames(path,width,height,reviewed)')
    db.executemany('INSERT INTO frames VALUES (?,20,20,?)',[('a.png',json.dumps({'boxes':[]})),('b.png',None)])
    db.commit(); db.close()
    with pytest.raises(ValueError,match='still require'):
        export_editor(editor,tmp_path/'out')
    export_editor(editor,tmp_path/'partial',True)
    assert (tmp_path/'partial/labels/a.txt').read_text()==''
    assert not (tmp_path/'partial/images/b.png').exists()
