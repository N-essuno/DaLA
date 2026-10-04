import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from scripts.run_sharded_dala_v2_pilots import prepare, document_shard, pilot_command


class ShardedPilotTests(unittest.TestCase):
    def test_partition_preserves_rows_splits_and_document_groups(self):
        rows=[dict(document_id='document-'+str(i//2),original=str(i),split='train') for i in range(20)]
        with TemporaryDirectory() as tmp:
            root=Path(tmp);inv=root/'inventory.json'
            inv.write_text(json.dumps({'languages':[{'language':'fo','paths':{},'file_sha256':{},'input_adapter':'canonical','profile':{'language':'fo'}}]}))
            with patch('scripts.run_sharded_dala_v2_pilots.check_sources'), patch('scripts.run_sharded_dala_v2_pilots.parents',side_effect=lambda e,s: rows if s=='train' else []):
                paths=prepare(inv,root/'out',4)
            observed=[]
            for i,p in enumerate(paths):
                command=pilot_command(p,root/'run')
                self.assertEqual(command[command.index('--languages')+1:command.index('--workers')],['fo'])
                entry=json.loads(p.read_text())['languages'][0]
                for split,path in entry['paths'].items():
                    for line in Path(path).read_text().splitlines():
                        row=json.loads(line);observed.append(row)
                        self.assertEqual(row['split'],split)
                        self.assertEqual(document_shard(row['document_id'],4),i)
            self.assertEqual(sorted(observed,key=lambda r:int(r['original'])),rows)
