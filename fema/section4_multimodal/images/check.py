"""Verify the packaged tensor against the delivered chips and source records."""
from pathlib import Path
from datetime import datetime,timedelta
import csv,hashlib,json
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open() as f: return list(csv.DictReader(f))

def main():
    receipt=json.loads((HERE/'receipt.json').read_text())
    for name,key in [('index.csv','index_sha256'),('tensors.npz','tensors_sha256'),('../context_keys.csv','context_keys_sha256')]:
        assert sha(HERE/name)==receipt[key]
    keys=rows(HERE.parent/'context_keys.csv')
    index=rows(HERE/'index.csv')
    assert [x['context_id'] for x in keys]==[x['context_id'] for x in index]
    included=[r for r in index if r['admitted']=='True']
    with np.load(HERE/'tensors.npz',allow_pickle=False) as p:
        assert p['context_id'].tolist()==[r['context_id'] for r in included]
        data=p['radar']
    assert data.dtype==np.float32 and data.shape==(len(included),2,128,128)
    for i,r in enumerate(included):
        f=HERE.parent/r['radar_path']
        assert sha(f)==r['chip_sha256']
        with Image.open(f) as chip:
            assert chip.mode=='P'
            val=np.asarray(chip).astype(float)
        mask=val>0
        np.testing.assert_array_equal(data[i,1],mask)
        np.testing.assert_allclose(data[i,0][mask]*127-32,(val[mask]-65)/2,atol=1e-5,rtol=0)
        assert (data[i,0][~mask]==0).all()
        cutoff=datetime.fromisoformat(r['intake_cutoff_utc'])
        assert max(datetime.fromisoformat(r[t]) for t in ['anchor_utc','png_last_modified_utc','wld_last_modified_utc'])+timedelta(hours=1)<cutoff
        # The central native pixel must fall within half a native pixel of the shared location.
        c=64
        assert abs(float(r['first_pixel_center_lon'])+c*.005-float(r['county_longitude'])) <= .002500001
        assert abs(float(r['first_pixel_center_lat'])-c*.005-float(r['county_latitude'])) <= .002500001
    for src in (HERE/'source').glob('*.json'):
        rec=json.loads(src.read_text())
        assert sha(src.with_suffix(''))==rec['sha256']
    assert len({r['weather_day'] for r in index})==receipt['source_times']
    for r in [included[0],included[-1]]:
        # Compare with direct slicing of the independently reopened national palette-index array.
        src=HERE/'source'/r['png_url'].rsplit('/',1)[1]
        with Image.open(src) as im:
            world=np.asarray(im); x,y=int(r['crop_left']),int(r['crop_top'])
            original=world[y:y+128,x:x+128].copy()
        with Image.open(HERE.parent/r['radar_path']) as chip:
            np.testing.assert_array_equal(original,np.asarray(chip))
    result=dict(status='PASS',contexts=len(index),tensor_samples=len(data),unique_png_times=receipt['source_times'],
                indexed_chips_checked=len(included),national_rasters_sampled=2,
                no_encoded_pixels=int((data[:,1].sum(axis=(1,2))==0).sum()),
                sha256=receipt['tensors_sha256'])
    (HERE/'checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)

if __name__=='__main__':main()
