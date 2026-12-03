"""Dated HRC eligibility. No fuzzy matching, forward report, or parent promotion."""
from datetime import date
from copy import deepcopy
import hashlib,json,re,unicodedata
from hrc_data import ARCHIVE,ARCHIVE_SHA256


def normalize_name(name):
    if not isinstance(name,str):return ''
    text=unicodedata.normalize('NFKD',name).encode('ascii','ignore').decode().lower()
    words=re.findall(r'[a-z0-9]+',text.replace('&',' and '))
    if words and words[0]=='the':words=words[1:]
    if words and words[-1]=='the':words=words[:-1]
    while words and words[-1] in {'inc','incorporated','corp','corporation','co','company'}:words.pop()
    return ''.join(words)


def load_archive():
    archive=deepcopy(ARCHIVE)
    payload=json.dumps(archive,ensure_ascii=True,separators=(',',':')).encode('utf-8')
    if hashlib.sha256(payload).hexdigest()!=ARCHIVE_SHA256:raise ValueError('HRC archive SHA256 mismatch')
    if set(archive)!={'schema_version','vintage_policy','reports'} or archive['schema_version']!=1:
        raise ValueError('Invalid HRC archive schema')
    expected={'year','published_at','available_at','source_url','release_url','pdf_sha256','top_score','employers'}
    seen=set()
    for r in archive['reports']:
        if set(r)!=expected or r['year'] in seen or r['top_score']!=100 or not r['employers']:
            raise ValueError('Invalid/duplicate HRC report')
        seen.add(r['year'])
        if date.fromisoformat(r['available_at'])<date.fromisoformat(r['published_at']):
            raise ValueError('HRC revision cannot precede publication')
    return archive


def report_at(archive,cutoff,max_age_days):
    cutoff=date.fromisoformat(str(cutoff)[:10])
    eligible=[r for r in archive['reports'] if date.fromisoformat(r['available_at'])<cutoff]
    if not eligible:raise ValueError('No HRC report available before '+str(cutoff))
    report=max(eligible,key=lambda r:r['available_at'])
    if (cutoff-date.fromisoformat(report['available_at'])).days>max_age_days:
        raise ValueError('HRC report exceeds configured age at '+str(cutoff))
    return report


def eligibility_names(report):

    return {normalize_name(n) for n in report['employers'] if normalize_name(n)}


def select_clients(rows,cfg):
    import pandas as pd
    frame=pd.DataFrame(rows)
    if frame.empty:raise RuntimeError('No HRC-qualified investable historical companies')
    selected=frame.sort_values(['market_cap','security_id'],ascending=[False,True]).drop_duplicates('company_id').head(cfg['client']['top_n'])
    if len(selected)<cfg['client']['minimum_holdings']:raise RuntimeError('Insufficient HRC client holdings')
    return selected.set_index('security_id')
