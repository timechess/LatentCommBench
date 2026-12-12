"""Transactional batch claims for dynamically shared offline draft generation."""
import json
import sqlite3
from pathlib import Path


def initialize(path, data, output):
    db=sqlite3.connect(path)
    db.execute('CREATE TABLE IF NOT EXISTS tasks (id TEXT PRIMARY KEY, split TEXT, inputs TEXT, owner TEXT, result TEXT)')
    for split in ('train','validation'):
        existing=Path(output)/f'{split}.jsonl'
        if existing.exists():
            # Only an interrupted final JSONL line may be discarded.
            raw=existing.read_text().splitlines();saved={};repaired=False
            for i,line in enumerate(raw):
                try: row=json.loads(line)
                except json.JSONDecodeError:
                    if i!=len(raw)-1:raise
                    repaired=True
                    continue
                if row['id'] in saved:raise ValueError('Duplicate draft ID')
                saved[row['id']]=row
            if repaired:
                existing.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in saved.values()))
        else:saved={}
        for line in (Path(data)/f'{split}.jsonl').open():
            row=json.loads(line);value=saved.get(row['id'])
            db.execute('INSERT OR IGNORE INTO tasks VALUES (?,?,?,?,?)',
                (row['id'],split,json.dumps(row['inputs']),None,json.dumps(value) if value else None))
    # Called by the coordinator only, after all old workers have stopped.
    db.execute('UPDATE tasks SET owner=NULL WHERE result IS NULL')
    db.commit();db.close()


def claim(db, owner, count):
    db.execute('BEGIN IMMEDIATE')
    rows=db.execute('SELECT id,split,inputs FROM tasks WHERE result IS NULL AND owner IS NULL ORDER BY rowid LIMIT ?', (count,)).fetchall()
    db.executemany('UPDATE tasks SET owner=? WHERE id=?',[(owner,r[0]) for r in rows])
    db.commit()
    return [(split,key,json.loads(inputs)) for key,split,inputs in rows]


def save(db, owner, rows):
    with db:
        for row in rows:
            cursor=db.execute('UPDATE tasks SET result=? WHERE id=? AND owner=? AND result IS NULL',
                (json.dumps(row,ensure_ascii=False),row['id'],owner))
            if cursor.rowcount!=1:raise ValueError('Draft is not owned by this worker')


def export(path, output):
    db=sqlite3.connect(path)
    assert db.execute('SELECT count(*) FROM tasks WHERE result IS NULL').fetchone()[0]==0
    for split in ('train','validation'):
        rows=[r[0] for r in db.execute('SELECT result FROM tasks WHERE split=? ORDER BY rowid',(split,))]
        target=Path(output)/f'{split}.jsonl';temporary=target.with_suffix('.tmp')
        temporary.write_text('\n'.join(rows)+'\n');temporary.replace(target)
    db.close()
