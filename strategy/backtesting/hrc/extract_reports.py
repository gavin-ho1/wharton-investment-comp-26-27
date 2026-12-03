"""Extract employer/score facts using PDF coordinates, never text column guessing.
Requires Poppler. Inputs and policy are explicit in a source manifest; no defaults.
"""
import argparse,json,re,subprocess,hashlib
from pathlib import Path
import xml.etree.ElementTree as ET


def extract(pdf,year):
    result=subprocess.run(['pdftotext','-bbox',str(pdf),'-'],check=True,capture_output=True,text=True)
    text=re.sub('[\x00-\x08\x0b\x0c\x0e-\x1f]','',result.stdout)
    ns={'x':'http://www.w3.org/1999/xhtml'};ratings={};pages={};conflicts=[]
    for number,page in enumerate(ET.fromstring(text).findall('.//x:page',ns),1):
        words=[{'text':w.text or '',**{k:float(v) for k,v in w.attrib.items()}} for w in page.findall('x:word',ns)]
        top=' '.join(w['text'] for w in words if w['yMin']<100)
        if year<=2020 and 'Employers with Ratings of 1OO Percent' not in top:continue
        headers=[w for w in words if w['text']=='Employer'];hqs=[w for w in words if w['text']=='Headquarters']
        years=[w for w in words if w['text']==str(2023 if year==2024 else year) and w['xMin']>float(page.attrib['width'])*.7 and w['yMin']<200]
        if not headers or not hqs or not years:continue
        header=max(headers,key=lambda w:w['yMin']);hq=min(hqs,key=lambda w:abs(w['yMin']-header['yMin']));x=min(years,key=lambda w:w['xMin'])['xMin']
        scores=sorted([w for w in words if abs(w['xMin']-x)<7 and header['yMin']+3<w['yMin']<740 and re.fullmatch(r'\d{1,3}',w['text']) and 0<=int(w['text'])<=100],key=lambda w:w['yMin'])
        for i,score in enumerate(scores):
            bottom=scores[i+1]['yMin']-1 if i+1<len(scores) else score['yMin']+10
            name=' '.join(w['text'] for w in sorted([w for w in words if header['xMin']-2<=w['xMin']<hq['xMin']-4 and score['yMin']-2<=w['yMin']<bottom],key=lambda w:(round(w['yMin']/2),w['xMin']))).strip()
            if not name:continue
            value=int(score['text'])
            if name in ratings and ratings[name]!=value:conflicts.append({'name':name,'old':ratings[name],'new':value,'page':number})
            ratings[name]=value;pages[name]=number
    if not ratings:raise ValueError('No HRC table rows extracted from '+str(pdf))
    # Conflicting non-top ratings do not affect the binary eligibility panel. A top
    # score conflict is ambiguous and must never be resolved by taking the maximum.
    for conflict in conflicts:
        if 100 in [conflict['old'],conflict['new']]:ratings.pop(conflict['name'],None);pages.pop(conflict['name'],None)
    return {'ratings':ratings,'pages':pages,'conflicts':conflicts}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',required=True);parser.add_argument('--pdf-dir',required=True);parser.add_argument('--output-dir',required=True)
    args=parser.parse_args();path=Path(args.manifest);manifest=json.loads(path.read_text())
    if set(manifest)!={'schema_version','vintage_policy','reports'} or manifest['schema_version']!=1:raise ValueError('Invalid source manifest schema')
    print('CONFIG SOURCE: '+str(path.resolve()));print(json.dumps({'manifest':manifest,'pdf_dir':str(Path(args.pdf_dir).resolve()),'output_dir':str(Path(args.output_dir).resolve())},indent=2))
    output=Path(args.output_dir);output.mkdir(parents=True,exist_ok=True)
    for report in manifest['reports']:
        expected={'year','published_at','available_at','source_url','release_url','pdf_sha256','top_score','pdf_filename'}
        if set(report)!=expected:raise ValueError('Invalid source report keys')
        pdf=Path(args.pdf_dir)/report['pdf_filename']
        if hashlib.sha256(pdf.read_bytes()).hexdigest()!=report['pdf_sha256']:raise ValueError('Source PDF hash mismatch: '+str(pdf))
        result=extract(pdf,report['year'])
        (output/(str(report['year'])+'.json')).write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({'year':report['year'],'rows':len(result['ratings']),'top_scores':sum(v==report['top_score'] for v in result['ratings'].values()),'conflicts':len(result['conflicts'])}))

if __name__=='__main__':main()
