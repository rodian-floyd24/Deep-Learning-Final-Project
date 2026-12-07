"""Freeze official activation-disjoint cohorts and bounded TAR windows."""
from collections import defaultdict
import hashlib
import json
import re

from acquire import DATA, HEADER, SAMPLE, now, write_json

inventory_path=DATA/"activation_inventory.json"
inventory=json.loads(inventory_path.read_text())
catalogue=(DATA/"catalogue.yaml").read_text()
regions=dict(re.findall(r'act_id: (\d+)\n\s+act_region: ([^\n]+)',catalogue))
source_shards={row["path"]:row for row in inventory["shards"]}
points=defaultdict(set)
for window in inventory["windows"]:
    shard=window["shard"]
    for event in {row["event"] for row in window["tiles"]}:
        group=sorted((row for row in window["tiles"] if row["event"]==event),key=lambda row:row["start"])
        eligible=[row["start"] for row in group if row["before_date"] and row["after_date"]>=row["event_date"]]
        if eligible:
            points[event].add((shard,eligible[len(eligible)//2]))
known=set(points)
official={k:set(v) for k,v in inventory["official_actids"].items()}
# Include all observed validation or test activations. For train, keep a
# capped, geography-balanced selection with country round-robin and
# activation-ID ordering within each region.
by_region=defaultdict(list)
for event in sorted(official["train"]&known,key=int):
    by_region[regions[event].strip()].append(event)
region_order=sorted(by_region,key=lambda name:hashlib.sha256(("kuro-region-v1|"+name).encode()).hexdigest())
train=[]
for depth in range(max(map(len,by_region.values()))):
    for region in region_order:
        if len(by_region[region])>depth:
            train.append(by_region[region][depth])
groups={
    "train":sorted(train[:12],key=int),
    "validation":sorted(official["validation"]&known,key=int),
    "test":sorted(official["test"]&known,key=int),
}
assert len(groups["test"])>=5 and len(groups["validation"])>=2 and len(groups["train"])>=8
limits={"train":24,"validation":12,"test":14}
requests=[]
for split,events in groups.items():
    for event in events:
        source=sorted(points[event])
        # For training prefer loci in the training archive if available,
        # but use the public source folders as containers only. The pinned
        # activation-based config is the authoritative split assignment.
        if split=="train":
            preferred=[p for p in source if source_shards[p[0]]["official_split"]=="train"]
            if preferred:
                source=preferred
        windows=min(len(source),2)
        if windows==1:
            indexes=[len(source)//2]
        else:
            indexes=[round(i*(len(source)-1)/(windows-1)) for i in range(windows)]
        length=(int((limits[split]+windows-1)/windows)+5)*SAMPLE
        for index in indexes:
            shard,anchor=source[index]
            size=source_shards[shard]["size"]
            offset=max(0,min(anchor-length//3,size-length))
            offset=offset//HEADER*HEADER
            requests.append({"split":split,"event":event,"shard":shard,"offset":offset,"length":length})
plan={
    "frozen_utc":now(),"model_input_uses_outcomes":False,
    "activation_inventory_sha256":hashlib.sha256(inventory_path.read_bytes()).hexdigest(),
    "config_source":"https://raw.githubusercontent.com/Orion-AI-Lab/KuroSiwo/4347ed173c4e48f5a9d578bb5fe8453706b08e5e/configs/train/data_config.json",
    "config_sha256":hashlib.sha256((DATA/"official_data_config.json").read_bytes()).hexdigest(),
    "description":"Official train/validation/test activation groups, sampled from a pinned public GRD release. The tar folder names alone overlap by activation and must not define the split.",
    "sample_selection":"Choose TAR windows anchored by metadata-only probes, with up to two separated windows per activation. Use SHA-256 ordering of eligible unique grid IDs per event to cap spatial samples. Only dates, geography, IDs and membership enter selection. Ignore publisher per-tile water/flood fractions.",
    "events":groups,"official_event_membership":inventory["official_actids"],
    "event_regions":{i:regions[i].strip() for ids in groups.values() for i in ids},
    "max_tiles_per_event":limits,"window_requests":requests,
}
write_json(DATA/"sample_plan.json",plan)
print({k:[(i,plan["event_regions"][i]) for i in v] for k,v in groups.items()})
print(f"{len(requests)} HTTP ranges, {sum(r['length'] for r in requests)/1e9:.3f} GB fetched without storing TAR archives.")
