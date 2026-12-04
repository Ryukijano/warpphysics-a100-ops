import json, os
# Rows go to $WARPPHYSICS_QUALIA_DIR (default warp_ops/results, relative to the working directory).
class _T:
    def __init__(self, name):
        d = os.environ.get('WARPPHYSICS_QUALIA_DIR', 'warp_ops/results')
        os.makedirs(d, exist_ok=True)
        self.p = os.path.join(d, 'qualia_rows_' + name + '.jsonl')
    async def write(self, rows, row_ids=None, **k):
        with open(self.p, 'a') as f:
            for r in rows: f.write(json.dumps(r, default=str) + '\n')
        return list(rows)
    async def flush(self, *a, **k):
        return None
def table(name=None, title=None, table_id=None, **k):
    return _T(str(name or table_id or title).replace('/', '_').replace(' ', '_')[:60])
