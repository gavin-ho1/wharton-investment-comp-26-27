"""Generate readable QC data modules from the reviewed local HRC archive.
All arguments are required. No compression, binary payloads, or runtime code loading.
"""
import argparse,hashlib,json
from pathlib import Path


def build(source,output):
    archive=json.loads(source.read_text())
    if set(archive)!={'schema_version','vintage_policy','reports'} or archive['schema_version']!=1:
        raise ValueError('Invalid source archive schema')
    reports=[];names=[]
    for report in archive['reports']:
        expected={'year','published_at','available_at','source_url','release_url','pdf_sha256','top_score','employers'}
        if set(report)!=expected:raise ValueError('Invalid report keys')
        report=dict(report)
        report['employers']=list(report['employers'])
        name='hrc_'+str(report['year'])
        if name in names:raise ValueError('Duplicate HRC report year')
        names.append(name);reports.append(report)
        text='"""Public HRC employer facts for '+str(report['year'])+'; readable source data.\nSource URL, publication/revision dates and PDF hash are below.\n"""\nREPORT = {\n'
        text+=''.join('    '+repr(k)+': '+repr(v)+',\n' for k,v in report.items() if k!='employers')
        text+="    'employers': [\n"+''.join('        '+repr(name)+',\n' for name in report['employers'])+'    ],\n}\n'
        if len(text.encode('utf-8'))>=32000:raise ValueError('Report exceeds cloud file limit: '+name)
        (output/(name+'.py')).write_text(text)
    runtime={'schema_version':archive['schema_version'],'vintage_policy':archive['vintage_policy'],'reports':reports}
    payload=json.dumps(runtime,ensure_ascii=True,separators=(',',':')).encode('utf-8')
    header='"""Readable HRC report registry; each report is an ordinary Python dictionary."""\n'
    imports=''.join('from '+name+' import REPORT as REPORT_'+str(report['year'])+'\n' for name,report in zip(names,reports))
    text=header+imports+'\nARCHIVE_SHA256 = '+repr(hashlib.sha256(payload).hexdigest())+'\n'
    text+='ARCHIVE = {\n    "schema_version": '+repr(archive['schema_version'])+',\n    "vintage_policy": '+repr(archive['vintage_policy'])+',\n    "reports": [\n'
    text+=''.join('        REPORT_'+str(report['year'])+',\n' for report in reports)+ '    ],\n}\n'
    (output/'hrc_data.py').write_text(text)
    return names,hashlib.sha256(payload).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();source=Path(args.source);output=Path(args.output)
    print('CONFIG SOURCE: explicit command-line arguments')
    print(json.dumps({'source':str(source.resolve()),'output':str(output.resolve())},indent=2))
    names,digest=build(source,output)
    print(json.dumps({'report_modules':names,'archive_sha256':digest},indent=2))

if __name__=='__main__':main()
