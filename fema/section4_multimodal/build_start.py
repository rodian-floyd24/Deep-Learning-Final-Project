"""Render an offline guide to the paired NOAA/NFIP teaching dataset."""
from html import escape
from pathlib import Path
from collections import Counter
import csv
import json

P=Path(__file__).resolve().parent
def records(path):
    with (P/path).open() as file:
        return list(csv.DictReader(file))
def link(path,label):
    return f'<a href="{escape(path,quote=True)}">{escape(label)}</a>'
def dollars(x):
    return f'${float(x):,.0f}'

def examples():
    contexts={r['context_id']:r for r in records('contexts.csv')}
    cases=Counter(r['context_id'] for r in records('claim_keys.csv'))
    quotes=[
        ('12101_20201111','Eta','The outer rain bands associated with Hurricane Eta continue to stream in from the south.'),
        ('12115_20170910','Irma','Approaching Irma is spreading bands of showers across central FL with areas of rain and a few thunderstorms')
    ]
    panes=[]
    controls=[]
    for i,(key,name,q) in enumerate(quotes):
        r=contexts[key]
        assert q in (P/r['text_path']).read_text() and len(q.split())<=20
        controls.append(f'<button type="button" aria-pressed="{str(i==0).lower()}" aria-controls="case-{i}" data-case="{i}">{name} · {r["weather_day"][:4]}</button>')
        panes.append(f"""
<article class="case" id="case-{i}">
<div class="pair">
<figure><img alt="NEXRAD base reflectivity centered on {r['county_name']} County on {r['weather_day']} at 18 UTC" src="{r['radar_path']}" width="256" height="256">
<figcaption>Radar reflectivity at 18:00 UTC · peak {float(r['peak_dbz']):g} dBZ.
Black pixels have no encoded return; coverage can be missing.</figcaption></figure>
<div><h3>{r['county_name']} County · {r['weather_day']}</h3>
<p class="muted">{r['split'].title()} · {cases[key]} matched positive-payment claim{'s' if cases[key]!=1 else ''}</p>
<blockquote>“{escape(q)}{'…' if q[-1]!='.' else ''}”</blockquote>
<p>Tampa Bay Area National Weather Service forecast discussion, issued {r['issue_utc'][11:16]} UTC. The radar crop spans 0.64° in each direction around the county’s representative point.</p>
<p>{link(r['text_path'],'Read the forecast text')} · {link(r['source_url'],'Original bulletin')} · {link(r['png_url'],'National radar source')}</p></div>
</div></article>""")
    return '<div class="switch" aria-label="Choose a weather event">' + ''.join(controls)+'</div>'+''.join(panes)

def results():
    if not (P/'demo/metrics.csv').is_file():
        return '<p>The notebook compares validation RMSE for each encoder with the no-rain hybrid and a single fitted calibration multiplier.</p>'
    metrics={r['model']:r for r in records('demo/metrics.csv') if r['split']=='validation'}
    names={'gamma':'Gamma GLM','hybrid':'Frozen no-rain hybrid','hybrid_scalar':'Hybrid + scalar calibration','radar':'Hybrid + radar CNN','text':'Hybrid + forecast text','radar_text':'Hybrid + both encoders'}
    dates={}
    if (P/'demo/date_sensitivity.csv').is_file():
        dates={r['model']:r for r in records('demo/date_sensitivity.csv')}
    headers='<th>Model</th><th>Per-claim RMSE</th>'
    if dates:headers+='<th>Equal-date RMSE</th>'
    body=''
    for key,label in names.items():
        body+=f'<tr><th scope="row">{label}</th><td>{dollars(metrics[key]["rmse"])}</td>'
        if dates:body+=f'<td>{dollars(dates[key]["equal_date_rmse"])}</td>'
        body+='</tr>'
    best=min(metrics,key=lambda k:float(metrics[k]['rmse']))
    interpretation=f'The {names[best]} had the lowest per-claim validation RMSE on this sample.'
    if dates:
        other=min(dates,key=lambda k:float(dates[k]['equal_date_rmse']))
        interpretation+=f' Giving each weather date equal weight favored the {names[other]}. Only 27 claims remain after the Eta date is removed, so model rankings are sensitive to the evaluation unit.'
    refs=link('demo/metrics.csv','All model scores')
    if (P/'audit/verification.json').is_file():refs+=' · '+link('audit/verification.json','Independent verification')
    if dates:refs+=' · '+link('demo/date_sensitivity.csv','Sensitivity to the Eta date')
    return f'<div class="table"><table><thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table></div><p>{interpretation} {refs}.</p>'

def main():
    receipt=json.loads((P/'data_receipt.json').read_text())
    assert receipt['matched_claims']==1950 and receipt['matched_contexts']==67
    install=(link('requirements-demo.txt','Python requirements')+' · ') if (P/'requirements-demo.txt').is_file() else ''
    nb=link('demo/multimodal_demo.html','View the executed notebook')+' · ' if (P/'demo/multimodal_demo.html').is_file() else ''
    page="""<!doctype html><html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Florida flood claims with radar and forecast text</title><style>
:root{font-family:system-ui,-apple-system,sans-serif;color:#183831;background:#f9f9f5;font-size:17px;line-height:1.55}
*{box-sizing:border-box}body{margin:0}main{max-width:960px;margin:auto;padding:38px 32px 65px}header{border-top:5px solid #1e6458}
h1,h2,h3{font-family:Georgia,serif;color:#173f34;line-height:1.13;font-weight:normal}h1{font-size:clamp(2rem,5vw,3.6rem);max-width:750px;margin:22px 0 12px}h2{font-size:1.82rem;margin:0 0 12px}h3{font-size:1.45rem;margin:0 0 5px}section{border-top:1px solid #bdc9be;margin-top:34px;padding-top:23px}p{margin:8px 0 12px;max-width:82ch}.lead{font-size:1.12rem}a{color:#145c50;text-underline-offset:3px}.nav{display:flex;flex-wrap:wrap;gap:9px;margin:19px 0}.nav a{border:1px solid #527c72;border-radius:4px;padding:7px 13px;text-decoration:none;background:white;font-weight:560}.nav a:first-child{background:#215d51;color:white}.fine,.muted,figcaption{color:#466056;font-size:.89rem}.switch{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0 17px}.switch button{background:transparent;border:1px solid #9caaa2;border-radius:4px;padding:6px 12px;font:inherit;color:#214b3e;cursor:pointer}.switch button[aria-pressed=true]{background:#dcece3;color:#163d31;border-color:#357566}.pair{display:grid;grid-template-columns:minmax(190px,260px) 1fr;gap:28px;align-items:start}.case{margin:10px 0 22px}.case[hidden]{display:none}figure{margin:0}figure img{display:block;width:100%;height:auto;image-rendering:pixelated;border:1px solid #527266}figcaption{margin:6px 0 0}blockquote{font-family:Georgia,serif;font-size:1.24rem;line-height:1.4;background:#edf1e9;border-left:3px solid #5e8778;padding:9px 14px;margin:13px 0}.units{display:grid;grid-template-columns:1fr 1fr;gap:20px 32px}.units h3{font-size:1.2rem}table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}th,td{padding:7px 9px;border-bottom:1px solid #cbd6cb}tr>*:first-child{text-align:left}tbody th{font-weight:normal}.table{overflow:auto}code{font-size:.9em}pre{white-space:pre-wrap;background:#eaf0e9;padding:12px 15px;overflow-wrap:anywhere}
@media(max-width:640px){main{padding:24px 16px 40px}.pair,.units{grid-template-columns:1fr;gap:15px}figure{max-width:275px}th,td{padding:6px;font-size:.86rem}}
</style></head><body><main><header><h1>Florida flood claims with radar and forecast text</h1>
<p class="lead">Use a radar image and a forecaster’s description of the same weather to predict a positive NFIP building payment. The package pairs 1,950 Florida claim records with 67 county-day radar crops and 30 Tampa Bay Area forecast discussions.</p>
<nav class="nav" aria-label="Open dataset or notebook"><a href="demo/multimodal_demo.ipynb">Open the notebook</a><a href="pilot.npz" download>Download training arrays</a><a href="contexts.csv" download>Download context index</a></nav></header>
<section><h2>One county, one weather day</h2>""" + examples() + """
<p class="fine">Each weather day is the earlier of the loss date and the day before opening. The join uses a conservative UTC-midnight cutoff. Text issue times and archived radar file timestamps were checked with a one-hour buffer. Carrier receipt times are unavailable.</p></section>
<section><h2>What each encoder learns</h2><div class="units">
<div><h3>Spatial patterns in radar</h3><p>Two convolution layers and pooling summarize the shape and intensity of local echoes. The input has separate channels for normalized reflectivity and recorded returns. Nearby claims can share the same 128 × 128 crop.</p></div>
<div><h3>Language in the forecast</h3><p>The model learns word embeddings from a training-only vocabulary. Masked attention pools up to 256 tokens into one forecast representation. The regional bulletin is shared across the counties covered by the office.</p></div></div>
<p>The combined model concatenates the two representations and learns a bounded multiplier on the frozen no-rain hybrid forecast. A single calibration multiplier tests whether the weather encoders add information beyond shifting every forecast together. """ + link('images/radar_examples.png','View example radar fields')+' · '+link('text/README.md','Forecast archive and cleaning')+'.</p></section>'+"""
<section><h2>Training and validation</h2>
<p>The 852 training claims span <strong>20 weather dates</strong> in 2015–2018. The 1,098 validation claims span <strong>10 weather dates</strong> in 2019–2020. During validation, 1,071 claims (97.54%) share November 11, 2020, during Eta. The scores describe this selected pilot; date-balanced scores make the influence of repeated storm conditions visible. Payments and errors are in 2025 dollars.</p>""" + results()+"""
</section><section><h2>Run the demonstration</h2><p>Extract the project archive. In a Python 3.12 environment, run the following commands from the folder containing this page.</p>
<pre><code>python -m pip install -r requirements-demo.txt
cd demo
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=600 --output rerun.ipynb multimodal_demo.ipynb</code></pre><p>Or open the notebook in Jupyter and choose <strong>Run All Cells</strong>. The arrays include targets, shared context indices, token IDs and masks, radar channels, and the baseline forecasts. The notebook runs against the extracted files.</p><p>""" + nb + install + link('RUNNING.txt','Running and file guide')+' · '+link('demo/demo.py','Training code')+' · '+link('data_receipt.json','Dataset checksums')+' · '+link('https://mesonet.agron.iastate.edu/docs/nexrad_mosaic/','IEM radar documentation')+' · '+link('https://forecast.weather.gov/glossary.php?word=area+forecast+discussion','NWS forecast discussion definition')+"""</p></section>
</main><script>const bs=[...document.querySelectorAll('[data-case]')];function show(i){bs.forEach((b,j)=>{b.setAttribute('aria-pressed',String(i===j));document.getElementById('case-'+j).hidden=i!==j})}bs.forEach((b,i)=>b.addEventListener('click',()=>show(i)));show(0)</script></body></html>"""
    (P/'start.html').write_text(page)
if __name__=='__main__':main()
