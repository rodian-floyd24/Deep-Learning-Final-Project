"""Find omitted official activations in sorted public GRD shards through bounded probes."""
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
import json
import re
from acquire import DATA, HEADER, get_range, records_in, write_json

SRC=DATA/"inventory.json"
j=json.loads(SRC.read_text())
conf=(DATA/"official_data_config.json").read_text()
official={
    label:set(re.findall(r'\d+',re.search(f'"{key}_acts"\\s*:\\s*\\[([^]]+)\\]',conf)[1]))
    for label,key in (("train","train"),("validation","val"),("test","test"))
}
parts={}
points={}
for group in ("test","train"):
    shards=[s for s in j["shards"] if s["official_split"]==group]
    starts=[]
    cursor=0
    local={}
    for shard in shards:
        starts.append(cursor)
        local[shard["path"]]=cursor
        cursor+=shard["size"]
    parts[group]=(shards,starts)
    points[group]=sorted({
        (local[w["shard"]]+m["start"],int(m["event"]))
        for w in j["windows"] if w["shard"] in local for m in w["tiles"]
    })
    if any(a[1]>b[1] for a,b in zip(points[group],points[group][1:])):
        raise ValueError("This release is not activation-sorted.")

def lookup(target):
    target=int(target)
    found=[]
    for group in ("test","train"):
        shards,starts=parts[group]
        anchors=points[group]
        before=[a[0] for a in anchors if a[1]<target]
        after=[a[0] for a in anchors if a[1]>target]
        if not(before and after):
            continue
        lo=max(before)
        hi=min(after)
        for _ in range(16):
            if hi-lo<2_000_000:
                break
            mid=(lo+hi)//2
            i=bisect_right(starts,mid)-1
            shard=shards[i]
            first=starts[i]
            start=max(0,min(mid-first-450_000,shard["size"]-2_650_240))
            start=start//HEADER*HEADER
            body=get_range(shard,start,2_650_240)
            meta=records_in(body,start)
            found.append({"shard":shard["path"],"offset":start,"tiles":meta})
            if not meta:
                break
            if any(m["event"]==str(target) and m["before_date"] for m in meta):
                return target,True,found
            l=[m["start"]+first for m in meta if int(m["event"])<target]
            h=[m["start"]+first for m in meta if int(m["event"])>target]
            thenlo=max([lo]+l)
            thenhi=min([hi]+h)
            if (thenlo,thenhi)==(lo,hi):
                break
            lo,hi=thenlo,thenhi
    return target,False,found

seen={m["event"] for w in j["windows"] for m in w["tiles"] if m["before_date"]}
targets=sorted((official["validation"]|official["test"])-seen,key=int)
extra=[]
with ThreadPoolExecutor(max_workers=10) as pool:
    for id,hit,steps in pool.map(lookup,targets):
        print(id,hit,len(steps),flush=True)
        extra+=steps
j["windows"]+=extra
j["official_actids"]={group: sorted(ids,key=int) for group,ids in official.items()}
write_json(DATA/"activation_inventory.json",j)
