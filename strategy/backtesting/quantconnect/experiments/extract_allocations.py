"""Convert QC Download Insights into a complete, checksum-verified target archive."""
import argparse,hashlib,json,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
from allocation_capture import read_insights


def extract(input_path,output_path,allow_partial=False):
    input_path=input_path.resolve();output_path=output_path.resolve()
    print('CONFIG SOURCE: command line\n'+json.dumps({'input':str(input_path),'output':str(output_path),'allow_partial':allow_partial},sort_keys=True))
    raw=input_path.read_bytes()
    archive=read_insights(json.loads(raw),allow_partial=allow_partial)
    output_path.write_text(json.dumps(archive,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'source_run_id':archive['source_run_id'],'dates':len(archive['allocations']),
        'holdings':sum(len(r['holdings']) for r in archive['allocations']),
        'input_sha256':hashlib.sha256(raw).hexdigest(),'output':str(output_path),'allow_partial':allow_partial},sort_keys=True))
    return archive

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--allow-partial',action='store_true',help='Salvage complete earlier dates from a failed run; never marks an incomplete archive ready for replay')
    args=parser.parse_args();extract(args.input,args.output,args.allow_partial)
