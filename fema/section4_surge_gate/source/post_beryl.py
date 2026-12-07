"""Enumerate later explicitly designated, mature U.S. NFIP storms on event metadata alone."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import re
from inputs import release, HERE


def main():
    # The 24-month opening requirement makes 2024-11-16 the last eligible loss date.
    # Exclude exact labels of storms previously reported rather than counting them again through this query.
    known=['Beryl','Debby','Francine','Helene','Milton']
    names=['Hurricane '+n for n in known]+['Tropical Storm '+n for n in known]
    query=" and ".join(["yearOfLoss eq 2024","dateOfLoss ge '2024-07-10T00:00:00.000Z'","dateOfLoss le '2024-11-16T00:00:00.000Z'",
        "openDate le '2024-11-16T00:00:00.000Z'","amountPaidOnBuildingClaim gt 0","floodEvent ne null"]+[f"floodEvent ne '{n}'" for n in names])
    cols=['id','state','floodEvent','asOfDate']
    sig=release.api.signature()
    rows,count,first=release.load_page('late_inventory',query,cols,0)
    logs=[first]
    with ThreadPoolExecutor(3) as jobs:
        for rr,total,pg in jobs.map(lambda skip:release.load_page('late_inventory',query,cols,skip),range(5000,count,5000)):
            assert total==count
            rows.extend(rr);logs.append(pg)
    assert release.api.signature()==sig and all(r['asOfDate'].startswith(release.ASOF) for r in rows)
    assert [r['id'] for r in rows]==sorted(set(r['id'] for r in rows))
    counts=Counter((r['floodEvent'],r['state']) for r in rows)
    receipt=dict(query=query,previously_seen=known,known_exact_labels_excluded=names,release=sig,metadata_only=True,rows=len(rows),
        label_by_state=[dict(floodEvent=n,state=s,n=v) for (n,s),v in counts.most_common()],pages=logs,code_sha256=release.sha(Path(__file__)))
    (HERE/'post_beryl_inventory.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(Counter(r['floodEvent'] for r in rows).most_common(),flush=True)
if __name__=='__main__':main()
