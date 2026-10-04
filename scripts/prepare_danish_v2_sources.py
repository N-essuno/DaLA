"""Pin document-backed Danish originals for the additional-only CPU campaign."""
import json
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download
import pyarrow.parquet as pq
from scripts.dala_v2 import ROOT,write,file_hash


def main():
    out=ROOT/'la_output/resources/danish-v2';out.mkdir(parents=True,exist_ok=True)
    lock_path=out/'source-lock.json'
    if lock_path.exists():lock=json.loads(lock_path.read_text())
    else:
        info=HfApi().dataset_info('wikimedia/wikipedia',files_metadata=True)
        files=[s.rfilename for s in info.siblings if s.rfilename.startswith('20231101.da/') and s.rfilename.endswith('.parquet')]
        if not files:raise ValueError('Missing Danish Wikipedia source')
        lock=dict(repo_id='wikimedia/wikipedia',revision=info.sha,files=files,language='da')
        write(lock_path,lock)
    destination=out/'documents.jsonl';receipts=[];counts={'scanned':0,'selected':0}
    with destination.with_suffix('.part').open('w') as output:
        for name in lock['files']:
            path=hf_hub_download(lock['repo_id'],name,repo_type='dataset',revision=lock['revision'])
            receipts.append(dict(file=name,sha256=file_hash(path)))
            for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
                for row in batch.to_pylist():
                    counts['scanned']+=1
                    if not 600<=len(row['text'])<=60000:continue
                    output.write(json.dumps(dict(language='da',source_document_id='da:'+str(row['id']),text=row['text'],title=row['title'],url=row['url'],source_file=name),ensure_ascii=False)+'\n')
                    counts['selected']+=1
    destination.with_suffix('.part').replace(destination)
    write(out/'sources.json',dict(sources=[dict(name='Wikipedia_da',dataset='wikimedia/wikipedia:da',revision=lock['revision'],language='da',license='CC-BY-SA-3.0; GFDL',path=str(destination),sha256=file_hash(destination),candidate_source_not_clean_gold=True)]))
    write(out/'receipt.json',dict(lock=lock,files=receipts,counts=counts,document_length_window=[600,60000],status='source_candidates_require_screen_and_audit'))
    print(counts,flush=True)

if __name__=='__main__':main()
