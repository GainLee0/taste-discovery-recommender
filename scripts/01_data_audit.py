"""Read-only audit of extracted KuaiRand-Pure CSVs. Python standard library only."""
import argparse, csv, json, collections, pathlib, math

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',default='data/raw'); args=p.parse_args()
    root=pathlib.Path(args.root); files=sorted(root.rglob('*_pure.csv'))
    if not files: raise SystemExit(f'No *_pure.csv files found under {root.resolve()}')
    report={}; ids={}; logs=[]
    for path in files:
        print(f'Auditing {path.name} ...',flush=True)
        with path.open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f); cols=reader.fieldnames or []; n=0; missing=collections.Counter(); flags={c:collections.Counter() for c in cols if c.startswith('is_') or c in ('tab','date')}; sets={c:set() for c in ('user_id','video_id') if c in cols}; ranges={}; issues=collections.Counter(); tags=collections.Counter()
            numeric=[c for c in ('time_ms','timestamp','play_time_ms','duration_ms') if c in cols]
            for row in reader:
                n+=1
                for c in cols:
                    if row.get(c) in (None,'','NaN','nan','NULL','null'): missing[c]+=1
                for c in sets:
                    if row.get(c): sets[c].add(row[c])
                for c,ctr in flags.items(): ctr[str(row.get(c))]+=1
                for c in numeric:
                    try:
                        v=float(row[c]); assert math.isfinite(v)
                        a,b=ranges.get(c,(v,v)); ranges[c]=(min(a,v),max(b,v))
                    except (ValueError,TypeError,AssertionError): issues[c+'_invalid']+=1
                if 'play_time_ms' in row and 'duration_ms' in row:
                    try:
                        play,dur=float(row['play_time_ms']),float(row['duration_ms'])
                        if dur<=0: issues['nonpositive_duration']+=1
                        if play<0: issues['negative_play_time']+=1
                        if dur>0 and play>dur: issues['play_exceeds_duration']+=1
                    except (ValueError,TypeError): pass
                if 'tag' in row: tags[str(row['tag'])]+=1
            report[path.name]={'rows':n,'columns':cols,'missing':dict(missing),'unique_ids':{c:len(s) for c,s in sets.items()},'numeric_ranges':ranges,'quality_flags':dict(issues),'distributions':{c:dict(v) for c,v in flags.items()},'top_tag_values':tags.most_common(10)}
            ids[path.name]=sets
            if path.name.startswith('log_'): logs.append(path.name)
    for name in logs:
        joins={}
        for key,prefix in [('user_id','user_features'),('video_id','video_features_basic')]:
            targets=[v[key] for k,v in ids.items() if k.startswith(prefix) and key in v]
            if targets and key in ids[name]:
                source=ids[name][key]; matched=len(source & targets[0]); joins[key]={'unique_log_ids':len(source),'matched':matched,'unmatched':len(source)-matched}
        report[name]['dimension_id_coverage']=joins
    print('\n=== AUDIT REPORT ===\n'+json.dumps(report,indent=2,ensure_ascii=False))
if __name__=='__main__': main()
