#!/usr/bin/env python3
"""Build a self-contained, offline review of sparse manual fiber references.

The report shows geometric match proposals, not independent human validation.
All coordinates must already be in zero-based, original-image XY pixels.
"""
from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
from pathlib import Path


def _json_default(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot encode {type(value).__name__} in reference report")


def build_reference_review(output_dir, records, comparison_rows, *, tracing_mode="full_auto") -> Path:
    """Write ``review.html`` and return its path.

    ``records`` supplies image_id, width, height, a preview path relative to the
    output directory, reference_traces ({reference_id, points}), and segments.
    Full-precision ``full_points`` are preferred for automatic curve display.
    ``comparison_rows`` supplies one geometric proposal per image/reference.
    No files, decisions, or source microscopy data are sent to a server.
    """
    notices = {
        "full_auto": "Fully automatic baseline: manual curves are used only for later comparison, never to generate automatic paths.",
        "eligibility_only": "Fragment eligibility control: usable fragments previously excluded for short length are included, without reconnecting them.",
        "auto_reconnected": "Fully automatic reconnection experiment: fragments are joined using image evidence, distance, and direction, without manual endpoints or curves.",
        "endpoint_assisted": "Skeleton endpoint assistance: supplied manual endpoints guide routing on a detected skeleton with crossings retained. These results are conditional on supplied endpoints and do not measure fully automatic detection accuracy.",
        "image_endpoint_assisted": "Continuous-image endpoint assistance: supplied manual endpoints define the query, and image evidence determines the intervening path. These results are conditional on supplied endpoints and do not measure fully automatic detection accuracy.",
        "directional_image_endpoint_assisted": "Direction-aware endpoint assistance: supplied manual endpoints define the query, while image evidence, local orientation, and turning costs determine the route. This semiautomatic development experiment does not measure fully automatic detection accuracy.",
        "beam_endpoint_assisted": "Continuous-direction beam endpoint assistance: supplied manual endpoints and image evidence guide a smooth-path search. This semiautomatic development experiment does not measure fully automatic detection accuracy.",
        "refined_endpoint_assisted": "Local image refinement: an endpoint-assisted initializer is adjusted using image evidence near that path. Manual interior coordinates are not supplied to the tracer. These results are conditional on supplied endpoints and do not measure fully automatic detection accuracy.",
        "local_segment_validation": "Automatic segment measurement validation: manual curves are cropped to the corresponding extent only after automatic paths are generated. These are local-span candidate matches, not whole-fiber reconstructions.",
        "automatic_extent_baseline": "Original fully automatic proposals: no manual endpoints are used to generate paths. One automatic path must cover the full manual annotation extent. Highlighted spans are cropped only for evaluation; they do not establish biological fiber instances.",
        "automatic_curved_gaps": "Fully automatic curved-gap connection: only image evidence and automatic fragment endpoints/tangents are used, without manual endpoints. Highlighted spans are evaluation-only crops; complete generated paths are stored separately.",
        "automatic_streamlines": "Fully automatic image seeding and bidirectional extension: the image determines seeds, directions, and stopping locations, without manual endpoints. Path identity over each full annotation extent still requires manual confirmation.",
    }
    if tracing_mode not in notices:
        raise ValueError(f"Unknown tracing_mode: {tracing_mode}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    images = []
    image_ids = set()
    reference_keys = set()
    for record in records:
        image_id = str(record["image_id"])
        if image_id in image_ids:
            raise ValueError(f"Duplicate image_id in report: {image_id}")
        image_ids.add(image_id)
        width, height = int(record["width"]), int(record["height"])
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions for {image_id}")
        preview_path = output_dir / record["preview"]
        media_type = mimetypes.guess_type(preview_path.name)[0] or "image/jpeg"
        encoded = base64.b64encode(preview_path.read_bytes()).decode("ascii")
        references = []
        for trace in record["reference_traces"]:
            key = (image_id, str(trace["reference_id"]))
            if key in reference_keys:
                raise ValueError(f"Duplicate reference_id in {image_id}: {key[1]}")
            reference_keys.add(key)
            references.append(dict(reference_id=trace["reference_id"], points=trace["points"]))
        segments = []
        segment_ids = set()
        for segment in record["segments"]:
            segment_id = str(segment["segment_id"])
            if segment_id in segment_ids:
                raise ValueError(f"Duplicate segment_id in {image_id}: {segment_id}")
            segment_ids.add(segment_id)
            points = segment.get("full_points")
            if points is None:
                points = segment.get("points", [])
            segments.append(dict(segment_id=segment_id, status=segment.get("status", ""),
                                 flags=segment.get("flags", []), points=points,
                                 waviness=segment.get("waviness")))
        images.append(dict(image_id=image_id, width=width, height=height,
                           treatment=record.get("treatment", ""),
                           coverslip=record.get("coverslip", ""),
                           preview=f"data:{media_type};base64,{encoded}",
                           reference_traces=references, segments=segments))
    rows = []
    row_keys = set()
    for row in comparison_rows:
        key = (str(row["image_id"]), str(row["reference_id"]))
        if key not in reference_keys:
            raise ValueError(f"Comparison row has no reference trace: {key}")
        if key in row_keys:
            raise ValueError(f"Duplicate comparison row: {key}")
        row_keys.add(key)
        rows.append(dict(row))
    # A new segmentation must not silently inherit decisions about older paths.
    identity = [{"id": r["image_id"], "width": r["width"], "height": r["height"],
                 "references": r["reference_traces"], "segments": r["segments"]} for r in images]
    identity_json = json.dumps(dict(mode=tracing_mode, images=identity), default=_json_default, sort_keys=True, separators=(",", ":"))
    dataset_key = "fiber-reference-review-v1-" + hashlib.sha256(identity_json.encode()).hexdigest()[:20]
    data = dict(images=images, rows=rows, storage_key=dataset_key, tracing_mode=tracing_mode)
    serialized = json.dumps(data, default=_json_default, ensure_ascii=False, allow_nan=False,
                            separators=(",", ":"))
    serialized = serialized.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    path = output_dir / "review.html"
    template = _HTML.replace('<div class="summary">', '<p class="notice amber">' + notices[tracing_mode] + '</p><div class="summary">', 1)
    if tracing_mode.endswith("endpoint_assisted"):
        template = template.replace("automatic curve", "endpoint-assisted curve").replace("Automatic curve", "Endpoint-assisted curve")
        template = template.replace("automatic tracing", "endpoint-assisted tracing")
        template = template.replace("cyan automatic", "cyan endpoint-assisted").replace("automatic − manual", "assisted − manual")
    if tracing_mode == "local_segment_validation":
        template = template.replace("manual traces", "local reference spans")
        template = template.replace("Whole-span candidate", "Local-span candidate").replace("Whole-span W difference", "Local-span W difference")
        template = template.replace("Partial or fragmented paths do not receive W errors for the whole manually traced fiber.", "This page compares W over matching local spans only; it does not infer whole-fiber W.")
    if tracing_mode.startswith("automatic_"):
        template = template.replace("Whole-span candidate", "Full annotated-extent candidate")
        template = template.replace("Confirm the same fiber span", "Confirm path identity within the annotated extent")
        template = template.replace("whole manually traced fiber", "full manual annotation extent")
        template = template.replace("Whole-span W difference", "Annotated-extent W difference")
        template = template.replace("Confirmation requires matching fiber identity and both endpoint extents.", "Confirmation applies only to this annotation extent. Inspect both the evaluation-only crop and the full source proposal; this does not confirm a complete biological fiber instance.")
        template = template.replace("Coverage: the proportion of the manual path near usable automatic curves; it does not establish fiber identity.", "Coverage: the best observed coverage of the annotation by a single generated path. Fragments are not combined, and coverage does not establish fiber identity.")
    html = template.replace("__REFERENCE_DATA__", serialized)
    path.write_text(html, encoding="utf-8")
    return path


_HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Manual fiber reference review</title>
<style>
:root{color-scheme:dark;--bg:#0b121b;--panel:#131f2c;--line:#2b3b4d;--muted:#a4b5c6;--ink:#edf3f9;--teal:#4de0cf;--amber:#ffc36b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,-apple-system,"Noto Sans",sans-serif}
button,input,select,textarea{font:inherit;color:inherit;background:#0d1723;border:1px solid var(--line);border-radius:7px;padding:7px 10px}
button{cursor:pointer}button:hover{border-color:var(--teal)}button:focus-visible,input:focus-visible,select:focus-visible,textarea:focus-visible,tr:focus-visible{outline:2px solid var(--teal);outline-offset:2px}button:disabled{opacity:.4;cursor:default}
label{display:inline-flex;gap:7px;align-items:center}input[type=checkbox]{accent-color:var(--teal)}h1{font-size:24px;letter-spacing:.02em;margin:0 0 6px}p{margin:5px 0}.muted{color:var(--muted)}.amber{color:var(--amber)}.teal{color:var(--teal)}
header{padding:24px 28px 18px;max-width:1640px;margin:auto}.topline{display:flex;justify-content:space-between;align-items:flex-start;gap:24px}.tag{color:var(--teal);font-size:12px;letter-spacing:.12em;margin-bottom:7px}.notice{max-width:1000px;color:var(--muted)}.save-note{font-size:12px;color:var(--muted);margin-top:6px}
.summary{display:flex;gap:9px;flex-wrap:wrap;margin-top:14px}.pill{background:var(--panel);border:1px solid var(--line);border-radius:30px;padding:5px 12px}.pill strong{font-variant-numeric:tabular-nums;margin-right:4px}
.workspace{max-width:1640px;margin:0 auto;padding:0 28px 28px;display:grid;grid-template-columns:330px minmax(0,1fr);gap:16px;align-items:start}.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;overflow:hidden}.panel-head{padding:14px;border-bottom:1px solid var(--line)}.panel-head select{width:100%;margin-top:6px}.image-name{display:block;font-size:12px;color:var(--muted);overflow-wrap:anywhere;margin-top:7px}.filters{display:flex;gap:7px;padding:10px 14px}.filters select{min-width:0;flex:1}.filters input{width:92px}.trace-list{overflow:auto;max-height:calc(100vh - 380px);min-height:230px}table{width:100%;border-collapse:collapse;font-size:12px}th{text-align:left;color:var(--muted);font-weight:500;background:#172434;position:sticky;top:0;z-index:1}td,th{padding:9px 10px;border-bottom:1px solid #243344}tbody tr{cursor:pointer}tbody tr:hover{background:#1b3041}tbody tr.selected{background:#174337;box-shadow:inset 3px 0 var(--teal)}.num{font-variant-numeric:tabular-nums}.small{font-size:12px}.table-foot{padding:10px 14px;border-top:1px solid var(--line);font-size:12px;color:var(--muted)}
.toolbar{display:flex;align-items:center;gap:12px;flex-wrap:wrap;padding:10px 14px;border-bottom:1px solid var(--line);font-size:12px}.toolbar .spacer{flex:1}.toolbar button{padding:5px 8px;font-size:12px}.canvas-wrap{height:clamp(340px,60vh,760px);background:#050b12;position:relative}canvas{width:100%;height:100%;display:block;touch-action:none;cursor:grab}canvas.dragging{cursor:grabbing}.canvas-help{position:absolute;bottom:10px;left:12px;font-size:11px;color:#d3e3f1;background:#07111bd9;padding:4px 8px;border-radius:5px;pointer-events:none}.selection{padding:15px 16px 17px}.selection-title{display:flex;align-items:center;gap:10px;flex-wrap:wrap;font-size:16px;font-weight:650}.badge{font-weight:450;font-size:12px;padding:2px 8px;background:#26384a;border-radius:4px}.measurements{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px;margin:12px 0}.metric{background:#0d1723;border-radius:7px;padding:9px 11px}.metric span{display:block;font-size:11px;color:var(--muted)}.metric strong{font-weight:550;font-size:17px;font-variant-numeric:tabular-nums}.editor{display:grid;grid-template-columns:minmax(170px,1.6fr) minmax(130px,1fr) minmax(180px,2fr);gap:10px;margin-top:14px}.editor label{display:block;color:var(--muted);font-size:12px}.editor select,.editor textarea{width:100%;margin-top:4px;font-size:13px}.editor textarea{resize:vertical;min-height:64px}.details{font-size:12px;color:var(--muted);overflow-wrap:anywhere}.empty{padding:20px;color:var(--muted)}.legend-dot{display:inline-block;width:18px;height:3px;vertical-align:middle;margin-right:5px}.review-help{margin-top:9px;font-size:11px;color:var(--muted)}
@media(max-width:1000px){header{padding:18px}.workspace{padding:0 18px 20px;grid-template-columns:260px minmax(0,1fr)}.editor{grid-template-columns:1fr 1fr}.editor label:last-child{grid-column:1/-1}.measurements{grid-template-columns:repeat(2,minmax(0,1fr))}.topline{gap:12px}h1{font-size:21px}}
@media(max-width:720px){.workspace{display:flex;flex-direction:column}.workspace>.panel{width:100%}.trace-list{max-height:220px;min-height:120px}.topline{flex-direction:column}.canvas-wrap{height:50vh}.editor{grid-template-columns:1fr}.editor label:last-child{grid-column:auto}.toolbar{gap:8px}.toolbar .spacer{display:none}}
</style>
</head>
<body>
<header>
<div class="topline"><div><div class="tag">COLLAGEN · MANUAL REFERENCE</div><h1>Manual fiber reference review</h1><p class="notice">Review John’s manual curves against automatic tracing. Geometric matches are review candidates and still need manual confirmation.</p><p class="notice">Manual annotations cover only some fibers; unmatched automatic curves cannot directly be counted as false positives.</p></div><div><button id="export">Export review CSV</button><div id="saveNote" class="save-note">Review decisions are stored only in this browser. Export a backup when finished.</div></div></div>
<div class="summary"><span class="pill"><strong id="imageCount">0</strong> images</span><span class="pill"><strong id="referenceCount">0</strong> manual traces</span><span class="pill"><strong id="reviewedCount">0</strong> reviewed</span><span class="pill"><strong id="proposedCount">0</strong> Whole-span candidate matches</span></div>
</header>
<main class="workspace">
<section class="panel"><div class="panel-head"><label for="imageSelect">Select image</label><select id="imageSelect"></select><span id="imageName" class="image-name"></span></div><div class="filters"><select id="statusFilter" aria-label="Filter match status"><option value="all">All match statuses</option value="matched">Whole-span candidate</option><option value="partial">Partial path</option><option value="fragmented">Multiple fragments</option><option value="ambiguous">Ambiguous match</option><option value="unmatched">No candidate match</option><option value="unreviewed">Not manually reviewed</option></select><input id="referenceSearch" placeholder="Trace ID" aria-label="Search manual trace IDs"></div><div class="trace-list"><table><thead><tr><th>ID</th><th>Match suggestion</th><th>Coverage</th><th>Manual</th></tr></thead><tbody id="traceRows"></tbody></table><div id="noRows" class="empty" hidden>No traces match these filters.</div></div><div class="table-foot">Coverage: the proportion of the manual path near usable automatic curves; it does not establish fiber identity.</div></section>
<section class="panel"><div class="toolbar"><label><input id="manualLayer" type="checkbox" checked><span><i class="legend-dot" style="background:#ffc36b"></i>Manual curves</span></label><label><input id="autoLayer" type="checkbox" checked><span><i class="legend-dot" style="background:#4de0cf"></i>Automatic curves</span></label><label><input id="endpointLayer" type="checkbox" checked>Endpoints</label><span class="spacer"></span><button id="fitSelected">Fit selected trace</button><button id="fitSource" hidden>View full source proposal</button><button id="fitAll">Full image</button><button id="previous" aria-label="Previous manual trace">←</button><button id="next" aria-label="Next manual trace">→</button></div><div class="canvas-wrap"><canvas id="viewer" aria-label="Manual and automatic curve overlay"></canvas><div class="canvas-help">Scroll to zoom · drag to pan · gold manual / cyan automatic</div></div><div class="selection"><div class="selection-title"><span id="traceTitle">Select a manual trace</span><span id="matchBadge" class="badge"></span></div><div class="measurements"><div class="metric"><span>Manual waviness (L/D)</span><strong id="referenceW">—</strong></div><div class="metric"><span id="autoWLabel">Selected automatic curve waviness</span><strong id="autoW">—</strong></div><div class="metric"><span id="errorWLabel">Whole-span W difference (automatic − manual)</span><strong id="errorW">—</strong></div><div class="metric"><span>Manual path coverage</span><strong id="coverage">—</strong></div></div><div id="candidateDetails" class="details"></div><div id="sourceContextLegend" class="details" hidden>Gray dashes: full source proposal; cyan highlight: evaluation-only crop.</div><div class="editor"><label>Selected automatic curve<select id="segmentSelect"></select></label><label>Manual review decision<select id="decisionSelect"><option value="">Not reviewed</option><option value="confirmed">Confirm the same fiber span</option><option value="reject">Reject this match</option><option value="uncertain">Uncertain</option></select></label><label>Notes<textarea id="note" placeholder="For example: wrong branch at a crossing, different endpoints, or partial coverage"></textarea></label></div><p class="review-help">Confirmation requires matching fiber identity and both endpoint extents. Partial or fragmented paths do not receive W errors for the whole manually traced fiber. Manual decisions do not overwrite the original analysis.</p></div></section>
</main>
<script id="referenceData" type="application/json">__REFERENCE_DATA__</script>
<script>
'use strict';
const DATA=JSON.parse(document.getElementById('referenceData').textContent);
const $=id=>document.getElementById(id);
const statusNames={matched:'Whole-span candidate',partial:'Partial path',fragmented:'Multiple fragments',unmatched:'No candidate match',ambiguous:'Ambiguous match',invalid_reference:'Invalid reference curve'};
const decisionNames={'':'Pending',confirmed:'Confirmed',reject:'Rejected',uncertain:'Uncertain'};
const rowMap=new Map(DATA.rows.map(r=>[key(r.image_id,r.reference_id),r]));
const imageCache=new Map();let decisions={},imageIndex=0,selectedId=null,view=null,transform=null,drag=null;
function key(imageId,referenceId){return String(imageId)+'\u001f'+String(referenceId)}
function record(){return DATA.images[imageIndex]}
function reference(){return record()?.reference_traces.find(r=>String(r.reference_id)===String(selectedId))}
function proposal(){return rowMap.get(key(record()?.image_id,selectedId))||{status:'unmatched'}}
function saved(){return decisions[key(record()?.image_id,selectedId)]||{}}
function suggestedId(){const p=proposal();return p.matched_segment_id||p.nearest_segment_id||''}
function chosenId(){const s=saved();return Object.hasOwn(s,'chosen_segment_id')?s.chosen_segment_id:suggestedId()}
function selectedSegment(){return record()?.segments.find(s=>String(s.segment_id)===String(chosenId()))}
function isEvaluationCrop(segment){return Boolean(segment?.flags?.includes('evaluation_only_crop'))}
function sourceIdForSegment(image,segmentId){const segment=image?.segments.find(s=>String(s.segment_id)===String(segmentId));if(!isEvaluationCrop(segment))return null;const row=DATA.rows.find(r=>r.image_id===image.image_id&&(String(r.matched_segment_id)===String(segmentId)||String(r.nearest_segment_id)===String(segmentId)));return row?.source_full_path_id||null}
function selectedSourceSegment(){const id=sourceIdForSegment(record(),chosenId());return id?record()?.segments.find(s=>String(s.segment_id)===String(id)):null}
function renderMetrics(){const p=proposal(),segment=selectedSegment(),crop=isEvaluationCrop(segment),source=selectedSourceSegment(),automatic=DATA.tracing_mode.startsWith('automatic_');$('referenceW').textContent=number(p.reference_waviness);$('autoW').textContent=number(segment?.waviness);$('autoWLabel').textContent=crop?'Evaluation-only crop waviness':automatic?'Full generated proposal waviness (not a matched-span comparison)':'Selected automatic curve waviness';$('errorWLabel').textContent=crop?'Matched-extent W difference (evaluation crop − manual)':'Whole-span W difference (automatic − manual)';$('errorW').textContent=(p.status==='matched'&&String(chosenId())===String(p.matched_segment_id))?number(p.waviness_error):'—';$('coverage').textContent=percent(p.coverage_fraction);$('fitSource').hidden=!source;$('fitSource').disabled=!source;$('sourceContextLegend').hidden=!source}

function finiteNumber(value){return typeof value==='number'&&Number.isFinite(value)}
function number(value,digits=4){return finiteNumber(value)?value.toFixed(digits):'—'}
function percent(value){return finiteNumber(value)?(100*value).toFixed(1)+'%':'—'}
function isReviewed(imageId,referenceId){return Boolean(decisions[key(imageId,referenceId)]?.decision)}
try{const stored=JSON.parse(localStorage.getItem(DATA.storage_key)||'{}');if(stored&&typeof stored==='object'&&!Array.isArray(stored))decisions=stored}catch(e){$('saveNote').textContent='This browser cannot retain review decisions. Export a CSV backup.'}
function persist(){try{localStorage.setItem(DATA.storage_key,JSON.stringify(decisions));$('saveNote').textContent='Saved in this browser. Export a CSV backup when finished.'}catch(e){$('saveNote').textContent='Browser storage is unavailable. You can still export the current decisions as CSV.'}}
function updateCounts(){const refs=DATA.images.reduce((n,i)=>n+i.reference_traces.length,0);let reviewed=0;for(const im of DATA.images)for(const ref of im.reference_traces)if(isReviewed(im.image_id,ref.reference_id))reviewed++;$('imageCount').textContent=DATA.images.length;$('referenceCount').textContent=refs;$('reviewedCount').textContent=reviewed;$('proposedCount').textContent=DATA.rows.filter(r=>r.status==='matched').length}
function visibleReferences(){const r=record();if(!r)return[];const filter=$('statusFilter').value,search=$('referenceSearch').value.trim();return r.reference_traces.filter(ref=>{const p=rowMap.get(key(r.image_id,ref.reference_id))||{status:'unmatched'};return(!search||String(ref.reference_id).includes(search))&&(filter==='all'||(filter==='unreviewed'?!isReviewed(r.image_id,ref.reference_id):p.status===filter))})}
function addCell(tr,value,className=''){const td=document.createElement('td');td.textContent=value;if(className)td.className=className;tr.appendChild(td)}
function renderTable(){const refs=visibleReferences(),body=$('traceRows'),fragment=document.createDocumentFragment();for(const ref of refs){const p=rowMap.get(key(record().image_id,ref.reference_id))||{status:'unmatched'},s=decisions[key(record().image_id,ref.reference_id)]||{};const tr=document.createElement('tr');tr.tabIndex=0;tr.dataset.referenceId=String(ref.reference_id);tr.classList.toggle('selected',String(ref.reference_id)===String(selectedId));tr.setAttribute('aria-selected',String(String(ref.reference_id)===String(selectedId)));addCell(tr,'#'+ref.reference_id,'num');addCell(tr,statusNames[p.status]||p.status||'—');addCell(tr,percent(p.coverage_fraction),'num');addCell(tr,decisionNames[s.decision||'']||'Pending');tr.addEventListener('click',()=>selectReference(ref.reference_id));tr.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();selectReference(ref.reference_id)}});fragment.appendChild(tr)}body.replaceChildren(fragment);$('noRows').hidden=refs.length>0;updateNavigation()}
function selectReference(id,fit=true){selectedId=id;renderTable();renderSelection();if(fit)fitSelected();else draw();const row=[...$('traceRows').rows].find(tr=>tr.dataset.referenceId===String(id));row?.scrollIntoView({block:'nearest'})}
function updateNavigation(){const refs=visibleReferences(),idx=refs.findIndex(r=>String(r.reference_id)===String(selectedId));$('previous').disabled=idx<=0;$('next').disabled=idx<0||idx>=refs.length-1}
function moveReference(step){const refs=visibleReferences(),idx=refs.findIndex(r=>String(r.reference_id)===String(selectedId));if(refs[idx+step])selectReference(refs[idx+step].reference_id)}
function renderSelection(){const ref=reference(),p=proposal(),s=saved(),segment=selectedSegment();const disabled=!ref;for(const id of ['segmentSelect','decisionSelect','note','fitSelected'])$(id).disabled=disabled;$('traceTitle').textContent=ref?'Manual trace #'+ref.reference_id:'Select a manual trace';$('matchBadge').textContent=ref?(statusNames[p.status]||p.status):'';renderMetrics();const options=document.createDocumentFragment();let opt=document.createElement('option');opt.value='';opt.textContent='None / no automatic curve selected';options.appendChild(opt);const ordered=[...(record()?.segments||[])].sort((a,b)=>Number(String(b.segment_id)===String(suggestedId()))-Number(String(a.segment_id)===String(suggestedId())));for(const candidate of ordered){opt=document.createElement('option');opt.value=candidate.segment_id;opt.textContent=(String(candidate.segment_id)===String(suggestedId())?'Candidate · ':'')+candidate.segment_id+(isEvaluationCrop(candidate)?' [Evaluation-only crop]':' ['+candidate.status+']')+' W='+number(candidate.waviness,3);options.appendChild(opt)}$('segmentSelect').replaceChildren(options);$('segmentSelect').value=chosenId();$('decisionSelect').value=s.decision||'';$('note').value=s.note||'';const flags=segment?.flags||[],sourceId=sourceIdForSegment(record(),chosenId());const scope=isEvaluationCrop(segment)?'The selected highlight is an evaluation-only crop, not an additional generated path. Full source proposal: '+(sourceId||'Unidentified')+'. Evaluation crop: '+(chosenId()||'None'):'Suggested automatic curve: '+(suggestedId()||'None');$('candidateDetails').textContent=ref?scope+'. Best single-path coverage: '+percent(p.best_individual_coverage_fraction)+(flags.length?'. Selected-curve QC: '+flags.join(', '):''):'No manual traces are available for review.'}
function updateDecision(){if(!reference())return;decisions[key(record().image_id,selectedId)]={chosen_segment_id:$('segmentSelect').value,decision:$('decisionSelect').value,note:$('note').value};persist();updateCounts();renderTable();renderMetrics();draw()}
function selectImage(index){imageIndex=Number(index);const r=record();selectedId=r?.reference_traces[0]?.reference_id??null;$('imageName').textContent=r?r.image_id+' · '+r.width+' × '+r.height+' px'+(r.coverslip?' · '+r.coverslip:''):'';$('referenceSearch').value='';$('statusFilter').value='all';renderTable();renderSelection();fitAll();if(r&&!imageCache.has(r.image_id)){const im=new Image();imageCache.set(r.image_id,im);im.onload=()=>{if(record()?.image_id===r.image_id)draw()};im.onerror=()=>{$('candidateDetails').textContent='The image preview could not be loaded.'};im.src=r.preview}else draw()}
function fitAll(){const r=record();if(!r)return;view={x:0,y:0,w:r.width,h:r.height};draw()}
function fitPoints(points){const finite=points.filter(p=>p.length>=2&&Number.isFinite(p[0])&&Number.isFinite(p[1]));if(!finite.length){fitAll();return}const xs=finite.map(p=>p[0]),ys=finite.map(p=>p[1]);const xmin=Math.min(...xs),xmax=Math.max(...xs),ymin=Math.min(...ys),ymax=Math.max(...ys),pad=Math.max(24,.12*Math.max(xmax-xmin,ymax-ymin));view={x:xmin-pad,y:ymin-pad,w:Math.max(xmax-xmin+2*pad,48),h:Math.max(ymax-ymin+2*pad,48)};draw()}
function fitSelected(){const ref=reference();if(!ref?.points?.length){fitAll();return}fitPoints([...ref.points,...(selectedSegment()?.points||[])])}
function fitSource(){const source=selectedSourceSegment();if(!source){fitSelected();return}fitPoints([...(reference()?.points||[]),...source.points])}
const canvas=$('viewer'),ctx=canvas.getContext('2d');
function path(points,color,width,alpha=1,dash=[]){if(!points||points.length<2)return;ctx.beginPath();let begun=false;for(const p of points){if(p.length<2||!Number.isFinite(p[0])||!Number.isFinite(p[1])){begun=false;continue}if(!begun){ctx.moveTo(p[0],p[1]);begun=true}else ctx.lineTo(p[0],p[1])}ctx.strokeStyle=color;ctx.lineWidth=width/transform.scale;ctx.globalAlpha=alpha;ctx.lineJoin='round';ctx.lineCap='round';ctx.setLineDash(dash.map(value=>value/transform.scale));ctx.stroke();ctx.setLineDash([]);ctx.globalAlpha=1}
function endpoints(points,color,label){if(!points?.length)return;for(const [idx,p] of [[0,points[0]],[1,points[points.length-1]]]){ctx.beginPath();ctx.arc(p[0],p[1],4/transform.scale,0,2*Math.PI);ctx.fillStyle=color;ctx.fill();ctx.strokeStyle='#050b12';ctx.lineWidth=1.3/transform.scale;ctx.stroke();ctx.font=`${11/transform.scale}px system-ui`;ctx.fillStyle=color;ctx.fillText(label+(idx?' E':' S'),p[0]+7/transform.scale,p[1]-6/transform.scale)}}
function draw(){const r=record();const dpr=window.devicePixelRatio||1,width=Math.max(1,canvas.clientWidth),height=Math.max(1,canvas.clientHeight);if(canvas.width!==Math.round(width*dpr)||canvas.height!==Math.round(height*dpr)){canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr)}ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle='#050b12';ctx.fillRect(0,0,width,height);if(!r||!view)return;const scale=Math.min(width/view.w,height/view.h),offsetX=(width-view.w*scale)/2-view.x*scale,offsetY=(height-view.h*scale)/2-view.y*scale;transform={scale,offsetX,offsetY,width,height};ctx.translate(offsetX,offsetY);ctx.scale(scale,scale);const im=imageCache.get(r.image_id);if(im?.complete&&im.naturalWidth)ctx.drawImage(im,0,0,r.width,r.height);const manual=$('manualLayer').checked,automatic=$('autoLayer').checked;if(automatic)for(const s of r.segments)if(s.status!=='rejected')path(s.points,'#4de0cf',.8,.2);if(manual)for(const ref of r.reference_traces)path(ref.points,'#ffc36b',.9,.35);const ref=reference(),auto=selectedSegment(),source=selectedSourceSegment();if(automatic&&source)path(source.points,'#c1cfdd',1.5,.85,[5,4]);if(manual&&ref)path(ref.points,'#ffc36b',2.7);if(automatic&&auto)path(auto.points,'#4de0cf',2.2);if($('endpointLayer').checked){if(manual&&ref)endpoints(ref.points,'#ffc36b','R'+ref.reference_id);if(automatic&&auto)endpoints(auto.points,'#4de0cf','A')}ctx.setTransform(dpr,0,0,dpr,0,0)}
function pointer(event){const rect=canvas.getBoundingClientRect();return{x:event.clientX-rect.left,y:event.clientY-rect.top}}
canvas.addEventListener('wheel',event=>{if(!transform||!view)return;event.preventDefault();const p=pointer(event),wx=(p.x-transform.offsetX)/transform.scale,wy=(p.y-transform.offsetY)/transform.scale,factor=Math.exp(Math.max(-1,Math.min(1,event.deltaY*.0015))),newW=Math.max(12,Math.min(record().width*4,view.w*factor)),newH=view.h*newW/view.w,rx=(wx-view.x)/view.w,ry=(wy-view.y)/view.h;view={x:wx-rx*newW,y:wy-ry*newH,w:newW,h:newH};draw()},{passive:false});
canvas.addEventListener('pointerdown',event=>{if(!view||!transform)return;canvas.setPointerCapture(event.pointerId);drag={point:pointer(event),view:{...view},scale:transform.scale};canvas.classList.add('dragging')});
canvas.addEventListener('pointermove',event=>{if(!drag)return;const p=pointer(event);view={...drag.view,x:drag.view.x-(p.x-drag.point.x)/drag.scale,y:drag.view.y-(p.y-drag.point.y)/drag.scale};draw()});
function stopDrag(){drag=null;canvas.classList.remove('dragging')}canvas.addEventListener('pointerup',stopDrag);canvas.addEventListener('pointercancel',stopDrag);
function csvCell(value){const s=value==null?'':String(value);return /[",\r\n]/.test(s)?'"'+s.replace(/"/g,'""')+'"':s}
function exportCsv(){const rows=[['image_id','reference_id','source_reference_id','chosen_segment_id','decision','note','source_full_path_id','selection_is_evaluation_crop']];for(const im of DATA.images)for(const ref of im.reference_traces){const p=rowMap.get(key(im.image_id,ref.reference_id))||{},s=decisions[key(im.image_id,ref.reference_id)]||{},chosen=Object.hasOwn(s,'chosen_segment_id')?s.chosen_segment_id:(p.matched_segment_id||p.nearest_segment_id||''),segment=im.segments.find(item=>String(item.segment_id)===String(chosen)),crop=isEvaluationCrop(segment),source=sourceIdForSegment(im,chosen)||(segment?chosen:'');rows.push([im.image_id,ref.reference_id,p.source_reference_id??ref.reference_id,chosen,s.decision||'',s.note||'',source,crop])}const csv='\ufeff'+rows.map(row=>row.map(csvCell).join(',')).join('\r\n')+'\r\n',url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'})),link=document.createElement('a');link.href=url;link.download='manual_reference_review.csv';document.body.appendChild(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000)}
$('imageSelect').addEventListener('change',e=>selectImage(e.target.value));$('statusFilter').addEventListener('change',renderTable);$('referenceSearch').addEventListener('input',renderTable);$('fitSelected').addEventListener('click',fitSelected);$('fitSource').addEventListener('click',fitSource);$('fitAll').addEventListener('click',fitAll);$('previous').addEventListener('click',()=>moveReference(-1));$('next').addEventListener('click',()=>moveReference(1));for(const id of ['manualLayer','autoLayer','endpointLayer'])$(id).addEventListener('change',draw);$('segmentSelect').addEventListener('change',()=>{$('decisionSelect').value='';updateDecision();renderSelection()});$('decisionSelect').addEventListener('change',updateDecision);$('note').addEventListener('input',updateDecision);$('export').addEventListener('click',exportCsv);new ResizeObserver(draw).observe(canvas.parentElement);
for(const [index,im] of DATA.images.entries()){const option=document.createElement('option');option.value=index;option.textContent=(im.treatment?im.treatment+' · ':'')+im.image_id;$('imageSelect').appendChild(option)}updateCounts();if(DATA.images.length)selectImage(0);else{$('imageName').textContent='No images available';renderSelection()}
</script>
</body></html>
'''
