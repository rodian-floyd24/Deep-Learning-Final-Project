"""Acquire an event-stratified compact pilot from official, immutable GRD TAR ranges."""
from __future__ import annotations
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import tarfile
import time
from threading import local
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
VERSION = "e8e61b7b1254b04bfa2b5e26d43db90cb86b5004"
REPO = "orion-ai-lab/Kuro-Siwo-Webdataset"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{VERSION}/"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/{VERSION}/"
CATALOG = "https://raw.githubusercontent.com/Orion-AI-Lab/KuroSiwo/4347ed173c4e48f5a9d578bb5fe8453706b08e5e/catalogue/catalogue.yaml"
HEADER = 512
SAMPLE = 1_820_160
PROBE_FRACTIONS = (0, .16, .33, .50, .66, .83, .995)
INFO_SUFFIX = b".info.json\x00"
CONNECTION = local()


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def get_range(shard, start, length):
    end = min(start + length, shard["size"]) - 1
    expected = f"bytes {start}-{end}/{shard['size']}"
    if not hasattr(CONNECTION, "session"):
        CONNECTION.session = requests.Session()
    for attempt in range(4):
        try:
            with CONNECTION.session.get(
                BASE + shard["path"],
                headers={"Range": f"bytes={start}-{end}"},
                stream=True, timeout=(12, 45),
            ) as response:
                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError(f"{shard['path']} did not serve the requested range: {response.status_code}")
                body = response.content
            if len(body) != end - start + 1:
                raise ValueError("Short archive response")
            return body
        except (requests.RequestException, ValueError) as error:
            if attempt == 3:
                raise
            time.sleep(.5 * (2 ** attempt))
    raise RuntimeError("unreachable")


def parse_header(body, offset):
    if offset < 0 or offset + HEADER > len(body) or body[offset+257:offset+262] != b"ustar":
        return None
    try:
        return tarfile.TarInfo.frombuf(body[offset:offset+HEADER], "utf-8", "strict")
    except tarfile.HeaderError:
        return None


def info_meta(meta):
    source = meta["sources"]
    event_day = str(meta["flood_date"]).split(" ")[0]
    before_choices = [
        (source[slot]["source_date"], key)
        for slot,key in (("SL1","sec1"),("SL2","sec2"))
        if source.get(slot) and str(source[slot].get("source_date", "9999")) < event_day
    ]
    before_date,before = max(before_choices, default=(None,None))
    return {
        "event": str(meta["actid"]), "grid_id": str(meta["grid_id"]), "event_date": event_day,
        "aoi": str(meta["aoiid"]), "before_product": before, "before_date": before_date,
        "after_date": source["MS1"]["source_date"], "geom_3857": meta["geom"],
    }


def records_in(body, offset, band_offsets=False):
    records = []
    marker = body.find(INFO_SUFFIX)
    while marker != -1:
        pos = marker - 6
        marker = body.find(INFO_SUFFIX, marker + len(INFO_SUFFIX))
        if pos < 0 or (offset+pos) % HEADER or not body[pos:pos+6].isdigit():
            continue
        member = parse_header(body, pos)
        if member is None or not member.name.endswith(".info.json") or pos+HEADER+member.size>len(body):
            continue
        meta = info_meta(json.loads(body[pos+HEADER:pos+HEADER+member.size]))
        meta["prefix"] = member.name.split(".",1)[0]
        # All seven leading NPY members are fixed 200832-byte payloads.
        meta["start"] = offset + pos - 7 * 201_728
        if band_offsets:
            start = meta["start"] - offset
            first = parse_header(body,start)
            if first is None or first.name != f"{meta['prefix']}.flood_vv.npy":
                continue
            records.append((meta,start))
        else:
            records.append(meta)
    return records


def shards():
    parts=[]
    for split in ["train","test"]:
        r=requests.get(API+split+"_GRD",timeout=25)
        r.raise_for_status()
        for item in r.json():
            if item["path"].endswith(".tar"):
                parts.append({"path":item["path"], "size":item["size"], "sha256": item.get("lfs",{}).get("oid"), "official_split":split})
    return parts


def find_window(item):
    shard,fraction=item
    offset = max(0,(int(shard["size"]*fraction)-700_000)//HEADER*HEADER)
    body=get_range(shard,offset,2_650_240)
    found=records_in(body,offset)
    if not found:
        raise ValueError(f"No intact metadata in {shard['path']} at {offset}")
    return {"shard":shard["path"],"fraction":fraction,"offset":offset,"tiles":found}


def probe(workers):
    catalogue=requests.get(CATALOG,timeout=30)
    catalogue.raise_for_status()
    (DATA/"catalogue.yaml").write_bytes(catalogue.content)
    parts=shards()
    args=[(shard,fraction) for shard in parts for fraction in PROBE_FRACTIONS]
    windows=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,part in enumerate(pool.map(find_window,args),1):
            windows.append(part)
            if i % 20==0:
                print(f"Metadata windows {i}/{len(args)}",flush=True)
    write_json(DATA/"inventory.json",{"source":BASE,"revision":VERSION,"catalogue_url":CATALOG,"shards":parts,"windows":windows})


def pool_radar(raw):
    """Return pooled radar dB and common native-pixel support.

    Accept [2,224,224] (post only) or [4,224,224] (before VV,VH, after VV,VH)
    linear-power bands. All supplied bands share finite positive support.
    """
    raw=np.asarray(raw,np.float32)
    if raw.ndim!=3 or raw.shape[0] not in (2,4) or raw.shape[1:]!=(224,224):
        raise ValueError(f"Invalid radar tile shape: {raw.shape}")
    valid=np.all(np.isfinite(raw)&(raw>0),axis=0)
    v=valid.reshape(112,2,112,2).sum((1,3))
    log=np.zeros_like(raw)
    np.log10(raw,out=log,where=np.broadcast_to(valid,raw.shape))
    summary=(10*log).reshape(len(raw),112,2,112,2).sum((2,4))
    pooled=np.full(summary.shape,np.nan,np.float32)
    np.divide(summary,v,where=v>=2,out=pooled)
    return pooled,valid


def pool_label(mask, validity, radar_support):
    """Strict majority among publisher-valid cells with paired radar support."""
    # The GRD mask metadata marks its own class code 3 as nodata, even
    # when the separate radar validity layer reports a valid observation.
    active=(validity==1)&radar_support&(mask!=3)
    if np.any(active & ~np.isin(mask,(0,1,2))):
        raise ValueError(f"Unexpected annotated label values: {np.unique(mask[active])}")
    votes=np.stack([((mask==c)&active).reshape(112,2,112,2).sum((1,3)) for c in (0,1,2)])
    v=votes.sum(axis=0)
    result=votes.argmax(axis=0).astype(np.int8)
    result[(v<2)|(votes.max(axis=0)*2<=v)]=-1
    return result


def files_for(body, start, key):
    contents={}
    for i in range(10):
        member=parse_header(body,start)
        if member is None or not member.name.startswith(key+"."):
            return None
        content_end=start+HEADER+member.size
        if content_end>len(body):
            return None
        contents[member.name.split(".",1)[1]]=body[start+HEADER:content_end]
        start=HEADER*((content_end+HEADER-1)//HEADER)
    return contents


def as_array(content):
    value=np.load(BytesIO(content),allow_pickle=False)
    if value.shape==(1,224,224):
        return value[0]
    if value.shape==(224,224):
        return value
    raise ValueError(f"Kuro Siwo array has unexpected shape {value.shape}")


def window_for(item):
    shard,offset,length=item
    cache_dir=DATA/".range_cache"
    cache_dir.mkdir(exist_ok=True)
    key=stable(f"{VERSION}|{shard['path']}|{offset}|{length}")
    cache=cache_dir/f"{key}.bin"
    expected=min(length,shard["size"]-offset)
    if cache.is_file() and cache.stat().st_size==expected:
        body=cache.read_bytes()
    else:
        body=get_range(shard,offset,length)
        pending=cache.with_suffix(".partial")
        pending.write_bytes(body)
        pending.replace(cache)
    result=[]
    for meta,start in records_in(body,offset,band_offsets=True):
        if meta["before_product"] is None or meta["after_date"] < meta["event_date"]:
            continue
        contents=files_for(body,start,meta["prefix"])
        if contents is not None:
            key=meta["before_product"]
            fields=[key+"_vv.npy",key+"_vh.npy","flood_vv.npy","flood_vh.npy","mask.npy","valid_mask.npy"]
            result.append((meta,{name:contents[name] for name in fields},shard["path"]))
    return result


def write_npz(path,**kw):
    tmp=path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream,**kw)
    tmp.replace(path)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def stable(s):
    return hashlib.sha256(("numpy-kuro-v1|" + s).encode()).hexdigest()


def sample(workers):
    inventory=json.loads((DATA/"inventory.json").read_text())
    split_plan=json.loads((DATA/"sample_plan.json").read_text())
    shards_by_path={x["path"]:x for x in inventory["shards"]}
    event_sets={name:set(events) for name,events in split_plan["events"].items()}
    limits={event:split_plan["max_tiles_per_event"][name] for name,events in event_sets.items() for event in events}
    retained={event:{} for event in limits}
    candidate_ids={event:set() for event in limits}
    specs=[
        (shards_by_path[row["shard"]],row["offset"],row["length"])
        for row in split_plan["window_requests"]
    ]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,rows in enumerate(pool.map(window_for,specs),1):
            for meta,files,path in rows:
                event=meta["event"]
                if event not in limits:
                    continue
                key=meta["grid_id"]
                candidate_ids[event].add(key)
                items=retained[event]
                if key in items:
                    continue
                if len(items)==limits[event]:
                    worst=max(items,key=stable)
                    if stable(key)>=stable(worst):
                        continue
                    del items[worst]
                items[key]=(meta,files,path)
            if i % 12 == 0:
                print(f"Sample windows {i}/{len(specs)} ({sum(map(len,candidate_ids.values()))} prospective tiles)",flush=True)
    selection={}
    omitted=[]
    for split,events in event_sets.items():
        limit=split_plan["max_tiles_per_event"][split]
        for event in sorted(events):
            candidates=list(retained[event].values())
            candidates.sort(key=lambda row:stable(row[0]["grid_id"]))
            chosen=candidates[:limit]
            if not chosen:
                omitted.append({"split":split,"event":event,"reason":"No complete, date-eligible tile in fixed ranges"})
                continue
            if len(chosen)<limit:
                print(f"Activation {event} supplies {len(chosen)}/{limit} paired tiles from the fixed windows",flush=True)
            selection[(split,event)]=chosen
    if {split for split,_ in selection} != set(event_sets):
        raise ValueError("The fixed source windows did not support all three cohorts.")
    # IDs are fixed before parsing or summarizing labels.
    x,y,group,ids,splits=[],[],[],[],[]
    withheld_y,withheld_ids,receipt_rows=[],[],[]
    for (split,event),selected in selection.items():
        for meta,contents,path in selected:
            key=meta["before_product"]
            x_array=np.stack([as_array(contents[name]) for name in (key+"_vv.npy",key+"_vh.npy","flood_vv.npy","flood_vh.npy")])
            image,support=pool_radar(x_array)
            target=pool_label(as_array(contents["mask.npy"]),as_array(contents["valid_mask.npy"]),support)
            x.append(image)
            y.append(target if split!="test" else np.full((112,112),-1,np.int8))
            if split=="test":
                withheld_y.append(target)
                withheld_ids.append(meta["grid_id"])
            group.append(event)
            ids.append(meta["grid_id"])
            splits.append(split)
            receipt_rows.append({**meta,"shard":path,"split":split})
    if len(ids)!=len(set(ids)):
        raise ValueError("Grid IDs overlap selected activation groups.")
    write_npz(DATA/"tiles.npz",x=np.stack(x),y=np.stack(y),event=np.asarray(group),tile_id=np.asarray(ids),split=np.asarray(splits))
    write_npz(DATA/"test_labels.npz",y=np.stack(withheld_y),tile_id=np.asarray(withheld_ids))
    write_json(DATA/"receipt.json",{
        "created_utc":now(), "source":BASE, "revision":VERSION,"catalogue_url":CATALOG,
        "files":{name:file_hash(DATA/name) for name in ("tiles.npz","test_labels.npz","sample_plan.json","inventory.json")},
        "layout":{"shape":[len(x),4,112,112],"band_order":["before_vv","before_vh","after_vv","after_vh"],
            "radar_units":"dB (convert supplied positive linear GRD power with 10 log10, then finite 2x2 dB mean)",
            "labels":{"ignore":-1,"land":0,"permanent_water":1,"flood":2}},
        "per_event_counts":[{"split":s,"event":e,"tiles":len(rows)} for (s,e),rows in selection.items()],
        "tiles":receipt_rows,"omitted_activations":omitted,"candidate_counts":{event:len(ids) for event,ids in candidate_ids.items()},
    })
    print("Kuro Siwo arrays ready:",len(x),len(withheld_ids),"test tiles",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("probe","sample"))
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    DATA.mkdir(exist_ok=True)
    (probe if args.action=="probe" else sample)(args.workers)
