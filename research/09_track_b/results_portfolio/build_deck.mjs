import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '../../..');
const out = path.join(root, 'output/presentations');
const pkg = process.argv[2];
const manifest = JSON.parse(await fs.readFile(path.join(pkg,'package.json'),'utf8'));
const entry = manifest.exports['.'].import ?? manifest.exports['.'].default ?? manifest.exports['.'];
const {Presentation,PresentationFile} = await import(pathToFileURL(path.join(pkg,entry)));
const p = Presentation.create({slideSize:{width:1280,height:720}});
const d = JSON.parse(await fs.readFile(path.join(here,'deck_snapshot.json'),'utf8'));
const C={ink:'#17333C',muted:'#47626D',teal:'#08786D',blue:'#3766A0',orange:'#A75030', pale:'#ECF4F2',gray:'#DCE7E7',white:'#FFFFFF'};
const blank={style:'solid',fill:'none',width:0};
const box=(s,x,y,w,h,fill)=>s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:blank});
function txt(s,text,x,y,w,h,size=24,color=C.ink,bold=false){
  const z=s.shapes.add({name:text.split('\n')[0].slice(0,65),geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:blank});
  z.text=text;
  z.text.style={typeface:'Aptos',fontSize:size,color,bold,insets:{left:0,right:0,top:0,bottom:0},verticalAlignment:'middle'};
  return z;
}
function notes(s,cue,source){s.speakerNotes.text=['Notes',cue,'','','Sources',source];}
function slide(title,section,sub,source,cue=sub){
  const s=p.slides.add();s.background.fill=C.white;
  txt(s,section.toUpperCase(),64,29,1100,25,16,C.teal,true);
  txt(s,title,64,66,1152,60,40,C.ink,true);
  txt(s,sub,64,133,1152,49,21,C.muted);
  box(s,64,652,1152,1,C.gray);
  txt(s,source,64,661,1080,26,14,C.muted);
  txt(s,String(p.slides.items.length).padStart(2,'0'),1164,660,52,26,14,C.teal,true);
  notes(s,cue,source);
  return s;
}
function rows(s,items,y=208){
  for(const [i,[head,body]] of items.entries()){
    const yy=y+i*105;
    box(s,64,yy+9,4,63,C.teal);
    txt(s,head,82,yy,1125,35,25,C.ink,true);
    txt(s,body,82,yy+38,1108,54,22,C.muted);
  }
}
function table(s,values,widths,y=213,h=305){
  const t=s.tables.add({rows:values.length,columns:values[0].length,left:64,top:y,width:1152,height:h,columnWidths:widths,values});
  for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){
    const z=t.getCell(r,c);z.fill=r===0?C.ink:r%2?C.pale:C.white;
    z.text.style={typeface:'Aptos',fontSize:20,bold:r===0||c===0,color:r===0?C.white:C.ink};
  }
  return t;
}
const pos=(left,top,width,height)=>({left,top,width,height});
const axis={textStyle:{typeface:'Aptos',fontSize:17,color:C.muted}};
const grid={style:'solid',fill:C.gray,width:1};
const pct=x=> (100*x).toFixed(2)+'%';
const mean=(r,k)=>r.reduce((a,x)=>a+x[k],0)/r.length;
const districts=['karak','hangu','kohistan'];
const pretty={karak:'Karak',hangu:'Hangu',kohistan:'Kohistan',UNet:'Vanilla UNet',UNetSE:'UNet + SE',UNetMFF:'UNet + MFF',UNetMFFSE:'UNet + MFF + SE',CustomSegformer:'SegFormer B3'};
const pilot='Track B pilot · overnight-district-pilot/sliding-window/comparison.csv';
const ext='Track B extension · architecture-extension/sliding-window/comparison.csv';
const trackA='Track A report · research/08_track_a/track_a_report.md';
const colors=[C.blue,C.teal,C.orange,'#725F98','#636B38'];
const names=['UNet','UNetSE','UNetMFF','UNetMFFSE','CustomSegformer'];
async function picture(s,file,left,top,width,height){
  const b=await fs.readFile(path.join(here,'figures',file+'.png'));
  s.images.add({blob:b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),contentType:'image/png',alt:file,fit:'contain',position:pos(left,top,width,height)});
}
function bars(s,title,categories,series,position=pos(64,198,1152,414),max=1){
  s.charts.add('bar',{title,position,categories,series,barOptions:{direction:'column',grouping:'clustered',gapWidth:75},
    hasLegend:series.length>1,legend:{position:'bottom',textStyle:{typeface:'Aptos',fontSize:17}},
    xAxis:axis,yAxis:{...axis,min:0,max,numberFormatCode:'0%',majorGridlines:grid}});
}
function flow(s,blocks,y=250){
  const w=252,gap=48;
  blocks.forEach(([head,body],i)=>{
    const x=64+i*(w+gap);
    box(s,x,y,w,173,i<2?C.pale:'#F3F5F5');
    box(s,x,y,w,5,i<2?C.teal:C.blue);
    txt(s,head,x+14,y+15,w-28,37,22,C.ink,true);
    txt(s,body,x+14,y+58,w-28,95,20,C.muted);
    if(i<blocks.length-1)txt(s,'→',x+w+10,y+64,30,40,29,C.teal,true);
  });
}

{
const s=p.slides.add();s.background.fill=C.ink;
box(s,65,92,72,5,'#78CFB7');
txt(s,'AI FOREST WATCH  /  IEEE IGARSS 2027',65,111,1130,40,21,'#A5E3D2',true);
txt(s,'Regional recoverability in\nmultispectral forest segmentation',65,193,1130,202,59,C.white,true);
txt(s,'When can a local threshold recover Forest recall?',68,434,1100,70,31,'#E3F5F0');
txt(s,'Faculty research briefing  ·  Results through '+d.date,68,616,1120,32,19,'#A5E3D2');
notes(s,'Open with the decision problem. A geographic failure can arise because the cutoff travels poorly or because the frozen scores do not separate Forest from non-Forest.','Track A and Track B results archive.');
}
{
const s=slide('The evidence supports a geographic diagnosis','Overview','A threshold can recover some missed Forest pixels. The amount of recoverable recall depends on where the model is deployed.',trackA+' · '+pilot);
rows(s,[['109 historical training records','Architecture changes produced conditional gains. Vanilla UNet remained competitive under controlled comparisons.'],
['Karak shows a large threshold gap','At a 5% target FPR, transferred recall was 16.6% and the frozen-score ceiling was 44.9%.'],
['Local adaptation remains the open experiment','The tested local and shrinkage rules did not reliably improve recall under the same realized false-positive cap.']]);
}
{
const s=slide('What the 109 historical runs established','History','The registry counts 109 main training records with execution evidence. It tracks 35 diagnostic attempts separately.','Phase 1 registry · Docs 2, 22, 35, 45, 50, 55–56');
table(s,[['Experiment family','What changed','What we learned'],
['Sampling and regularization','Dense crops → random-16 and matched update budgets','Early overfitting persisted. Crop redundancy alone did not explain the plateau.'],
['Spatial leakage correction','Separated source tiles before cropping','Legacy scores and source-separated scores represent different evaluation conditions.'],
['Architecture and modality','UNet variants and SegFormer B3 · RGB and MS','Gains depended on checkpoint, geography and metric. Vanilla UNet remained competitive.'],
['Paired depth and oracle','Matched stream diagnostics and eight-model oracle','Early convergence and complementary errors motivated new hypotheses about transfer.']],[250,345,557],205,380);
}
{
const s=slide('Diagnostics narrowed the research question','Research selection','The project moved from architecture rankings toward explanations that can be tested across geographies.','Phases 1–7 · research/06_hypothesis_validation/executive_summary.md · research/07_proposal_debate/');
flow(s,[['Phases 1–2','Recovered the runs and separated comparable protocols.'],['Phases 3–4','Debated failure modes and developed testable ideas.'],['Phases 5–6','Checked transfer assumptions and ran eight frozen probes.'],['Phase 7','Challenged novelty and prioritized geographic recoverability.']],228);
txt(s,'Controls retained: minimum validation loss, fixed evaluation support and explicit Forest omission metrics.',64,487,1140,69,23,C.muted);
notes(s,'Checkpoint choice shifted the accuracy/Forest-recall balance in all eight archived pairs. Accuracy rose in eight of eight and Forest recall fell in eight of eight. Seven lost Forest IoU. These observations motivated controls for the geographic study.','Phase 6 executive summary; Phase 7 research decision brief.');
}
{
const s=slide('A recall ceiling separates two failure modes','Method','Fix an allowable non-Forest false-positive rate (FPR), then compare operating points from the same frozen score map.',trackA);
flow(s,[['Frozen score','Produce a Forest score for each valid pixel.'],['Remote cutoff','Fit on calibration sources and measure target recall and FPR.'],['Target ceiling','Sweep test labels retrospectively under the same FPR cap.'],['Interpretation','Large gap suggests room for adaptation. A low ceiling points to weak ranking.']],226);
txt(s,'The ceiling uses target labels. A deployable threshold must be fitted without those evaluation labels.',64,482,1152,85,25,C.teal,true);
}
{
const s=slide('Track A found large regional differences','Track A · recoverability','Previously inspected larger AFW test archive · 117 sources across 16 regions · eight minimum-loss recipes',trackA+' · tables/complete_regions.csv');
const vals=[['Abbottabad',.338,.317,.092],['Hangu',.114,.459,.194],['Haripur',.681,.765,.531],['Karak',.730,.826,.637],['Upper Dir',.761,.575,.296]];
table(s,[['Region','Observed Forest AP','AP at common 25% prior','Recall ceiling at 5% FPR'],...vals.map(r=>[r[0],...r.slice(1).map(pct)])],[235,270,320,327],208,313);
txt(s,'Prevalence reweighting changes the ordering and leaves substantial regional variation in discrimination.',64,550,1140,62,24,C.teal,true);
}
{
const s=slide('Local fitting exceeded the false-positive budget','Track A · adaptation','Two requested local labeled tiles · averages across eight checkpoints and three label draws',trackA+' · tables/primary_policy_summary.csv');
const policy=Object.fromEntries(d.policies.map(x=>[x.method,x]));
const keys=['default','global_equal','local','shrink_cdf_k4','shrink_cdf_k8'];
bars(s,'Forest recall and realized FPR',['Default','Pooled','Local only','Shrinkage','Stronger shrinkage'],[
{name:'Forest recall',values:keys.map(k=>policy[k].recall),fill:C.blue},
{name:'Realized FPR',values:keys.map(k=>policy[k].fpr),fill:C.orange}],pos(64,188,1152,360),.8);
txt(s,'Local fitting reached 52.29% recall at 14.95% FPR. Pooled and shrinkage reached 44.66% and 41.40% recall, respectively.',68,562,1140,65,22,C.ink,true);
notes(s,'The FPR target was 5%. Equal-information pooling used the same local labels. Primary shrinkage realized 5.14% FPR versus 5.26% for pooling. Its estimated recall difference was −3.26 pp with a conditional regional bootstrap interval from −13.63 to +6.12 pp.','Track A report, primary_policy_summary.csv, and paired_robustness.csv.');
}
{
const s=slide('Track B evaluates a held district at a time','Track B · protocol','18 pilot fits cover 2 architectures × 3 held districts × 3 seeds. Each held district has a separate calibration set.',pilot+' · Track B provenance and external results');
table(s,[['Held district','Test tiles','Pilot model recipes','Seeds'],['Karak','66','Vanilla UNet-MS and UNet + SE-MS','42, 123, 2024'],['Hangu','40','Vanilla UNet-MS and UNet + SE-MS','42, 123, 2024'],['Kohistan','186','Vanilla UNet-MS and UNet + SE-MS','42, 123, 2024']],[205,155,540,252],217,240);
txt(s,'Training uses random-16 crops. Stride-8 testing stitches 289 overlapping windows per 256 × 256 tile and scores each valid pixel once.',64,474,1152,75,23,C.ink,true);
txt(s,'Archived tiles were assigned by filename district. Acquisition footprints remain unverified.',64,566,1152,49,20,C.muted);
}
{
const s=slide('Karak had the largest gap at the 5% target','Track B · baseline', 'Pilot means across six training runs per district · stitched stride 8 · frozen minimum-loss checkpoints',pilot);
const t=districts.map(k=>d.original.filter(r=>r.district===k));
bars(s,'Forest recall',districts.map(k=>pretty[k]),[
{name:'Threshold fitted elsewhere',values:t.map(g=>mean(g,'stitched_recall_at_5pct_calibrated')),fill:C.blue},
{name:'Retrospective ceiling',values:t.map(g=>mean(g,'stitched_recall_ceiling_5pct')),fill:C.teal}],pos(64,190,1152,355),.65);
txt(s,'Realized FPR was 0.62% in Karak, 3.71% in Hangu and 3.51% in Kohistan. One Hangu run exceeded 5%.',64,560,1140,60,22,C.ink,true);
notes(s,'Karak averages 16.62% transferred recall and 44.87% ceiling recall, a 28.25 pp gap. Hangu averages 33.11% and 38.36%, and Kohistan averages 43.09% and 52.79%. A score ceiling is retrospective. At a fixed cap it measures score ordering and available recall headroom.','Track B pilot sliding-window comparison.csv.');
}
{
const s=slide('The same score map can reveal different errors','Track B · qualitative','Illustrative held tiles · Vanilla UNet-MS · seed 42 · same scores under two cutoffs',pilot+' · qualitative_tile_selection.json');
await picture(s,'08_qualitative_error_maps',228,173,824,474);
notes(s,'Example tiles use median positive Forest prevalence within each district, with ties broken by source ID. In the Karak example, a lower cutoff recovers some missed reference Forest and can add commission. Compare the persistent Forest misses in Hangu. Individual tile FPR may exceed the district-level cap. These examples illustrate the mechanism without establishing region-wide rates or label correctness.','Results portfolio qualitative_tile_selection.json, archived stitched NPZ maps, and 08_qualitative_error_maps.png.');
}
{
const s=slide('Stride 8 changed average Forest IoU modestly','Track B · inference geometry','Same checkpoints and test pixels · 128-pixel windows · fixed threshold 0.50',pilot);
const shifts=districts.map(k=>{const g=d.original.filter(r=>r.district===k);return [pretty[k],...['accuracy','forest_iou','recall'].map(m=>pct(mean(g,'quadrant_'+m))+' → '+pct(mean(g,'stitched_'+m)))];});
table(s,[['Held district','Test accuracy','Forest IoU','Forest recall'],...shifts],[210,308,310,324],213,252);
const improved=d.original.filter(r=>r.stitched_forest_iou>r.quadrant_forest_iou).length;
txt(s,`Stride 8 improved Forest IoU in ${improved} of 18 pilot runs. Mean Forest recall fell in every district.`,64,484,1152,60,23,C.teal,true);
txt(s,'The legacy crop-pooled stride-8 sensitivity uses repeated pixel votes and a smaller footprint.',64,559,1152,53,20,C.muted);
}
{
const s=slide('All 27 architecture-extension runs are complete','Track B · completed results',`Snapshot ${d.date} · nine completed jobs per architecture · one 18-channel recipe per job`,ext+' · architecture-extension/status.json');
const a=names.slice(2);
const vals=a.map(n=>[pretty[n],String(d.quadrants.filter(r=>r.architecture===n).length),String(d.extension.filter(r=>r.architecture===n).length),'9']);
table(s,[['Architecture','Training + quadrant done','Stride-8 results saved','Planned'],...vals,['Total',String(d.quadrants.length),String(d.extension.length),String(d.total)]],[320,317,330,185],213,305);
txt(s,'SegFormer B3 uses its established pretrained encoder and optimizer schedule. Comparisons reflect full model recipes.',64,547,1140,70,22,C.muted);
}
{
const s=slide('Accuracy can hide large differences in Forest overlap','Track B · matched results','Each dot is one completed architecture × district × seed result · cutoff 0.50 · available checkpoint pairs',ext+' · '+pilot);
const cases=new Set(d.extension.map(r=>r.district+'-'+r.seed));
const points=[...d.original.filter(r=>cases.has(r.district+'-'+r.seed)),...d.extension];
s.charts.add('scatter',{title:'Test accuracy versus Forest IoU',position:pos(64,194,1152,407),scatterOptions:{style:'marker'},hasLegend:true,legend:{position:'bottom',textStyle:{typeface:'Aptos',fontSize:17}},
series:names.map((n,i)=>{const g=points.filter(r=>r.architecture===n);return{name:pretty[n],xValues:g.map(r=>r.stitched_accuracy),values:g.map(r=>r.stitched_forest_iou),fill:colors[i],marker:{symbol:['circle','square','diamond','triangle','x'][i],size:8,fill:colors[i]}};}),
xAxis:{...axis,title:{text:'Test accuracy'},min:.65,max:1,numberFormatCode:'0%',majorGridlines:grid},yAxis:{...axis,title:{text:'Forest IoU'},min:0,max:.75,numberFormatCode:'0%',majorGridlines:grid}});
txt(s,'Horizontal axis  Test accuracy     /     Vertical axis  Forest IoU',65,609,1148,29,17,C.muted);
}
{
const complete=districts.flatMap(k=>[42,123,2024].map(seed=>({k,seed}))).filter(({k,seed})=>names.slice(2).every(a=>d.extension.some(r=>r.district===k&&r.seed===seed&&r.architecture===a)));
const selected=[...d.original,...d.extension].filter(r=>complete.some(x=>x.k===r.district&&x.seed===r.seed));
const s=slide('The complete matrix compares all five model recipes','Track B · matched results',`Stitched stride 8 · means over ${complete.length} matched district–seed cells per recipe`,ext+' · '+pilot);
table(s,[['Architecture','Runs','Accuracy','Forest recall','Forest IoU','5% recall ceiling'],...names.map(a=>{const g=selected.filter(r=>r.architecture===a);return [pretty[a],String(g.length),...[ 'stitched_accuracy','stitched_recall','stitched_forest_iou','stitched_recall_ceiling_5pct'].map(k=>g.length?pct(mean(g,k)):'—')];})],[266,102,163,185,176,260],207,361);
txt(s,'Each district and seed contributes equally to the recipe mean. The district results show where rankings diverge.',64,581,1152,49,19,C.muted);
}
{
const all=[...d.original,...d.extension];
const s=slide('Forest IoU leaders vary by district','Track B · completed matrix','Stitched stride 8 · cutoff 0.50 · three trained seeds per architecture and district',ext+' · '+pilot);
bars(s,'Forest IoU by held district',districts.map(k=>pretty[k]),names.map((n,i)=>({
name:pretty[n],fill:colors[i],values:districts.map(k=>mean(all.filter(r=>r.architecture===n&&r.district===k),'stitched_forest_iou'))
})),pos(64,187,1152,377),.75);
txt(s,'MFF leads in Hangu. MFF+SE leads in Karak and Kohistan. Hangu remains the weakest district for every recipe.',64,573,1152,56,22,C.ink,true);
}
{
const all=[...d.original,...d.extension];
const s=slide('Karak’s scores have room for substantial recall recovery','Track B · all 45 checkpoints','Stitched stride 8 · each district mean covers five architectures and three seeds · 5% FPR target',ext+' · '+pilot);
const t=districts.map(k=>all.filter(r=>r.district===k));
table(s,[['Held district','Transferred recall','Realized FPR','Recall ceiling','Ceiling gap'],...t.map((g,i)=>[
pretty[districts[i]],pct(mean(g,'stitched_recall_at_5pct_calibrated')),pct(mean(g,'stitched_realized_fpr')),
pct(mean(g,'stitched_recall_ceiling_5pct')),((mean(g,'stitched_recall_ceiling_5pct')-mean(g,'stitched_recall_at_5pct_calibrated'))*100).toFixed(2)+' pp'
])],[224,250,210,233,235],219,254);
txt(s,'Karak used only 0.44% FPR on average. Hangu crossed the 5% cap in 2/15 runs. Kohistan crossed it in 1/15.',64,493,1152,87,25,C.teal,true);
notes(s,'The ceiling is fitted on test labels for diagnostic purposes. Karak had no run over the cap. Other districts can average below the cap while individual runs exceed it.','Complete Track B budget table and stitched comparison CSVs.');
}
{
const s=slide('The visual audit pairs identical tiles across models','Track B · qualitative audit','All 45 score maps checked on 292 distinct held tiles across three filename districts.', 'qualitative_audit.py · qualitative_tile_counts.csv.gz');
rows(s,[['Quantitative coverage','Aggregate all three seeds at cutoff 0.50 and at a cutoff calibrated elsewhere for 5% FPR. Verify published confusion counts.'],
['Spatial error groups','For mixed-class tiles, compare pixels within three pixels of the opposite valid label with pixels farther away.'],
['Six matched examples','Use seed 42 for all five models. Show a median-prevalence tile and a high-disagreement tile from each district.']]);
notes(s,'High-disagreement examples are selected by maximum spread in Forest IoU among mixed tiles with at least 256 Forest pixels, excluding the median-prevalence example. Their purpose is to expose failure modes. District-wide and stratum summaries use all tiles meeting the respective definition.','qualitative_audit.py; qualitative_selection_all_models.json; qualitative_strata_by_run.csv.');
}
for(const [k,title,sub,cue] of [
['karak','Karak shows missed patches even in the strongest recipes','On the median-prevalence tile, MFF, MFF+SE and SegFormer found zero reference Forest pixels at cutoff 0.50.','MFF+SE leads on district mean Forest IoU (37.1%) and 5% recall ceiling (55.4%). On the high-disagreement tile, vanilla reaches 71.5% IoU and SegFormer 16.5%.'],
['hangu','Hangu combines Forest omissions and false alarms','MFF recovers more Forest on the disagreement tile. On the median-prevalence tile, every model has low IoU.','MFF leads on district mean Forest IoU (16.3%) and ceiling (42.7%). Its high-disagreement tile detects 3,068 of 4,524 Forest pixels with 1,423 false positives. SegFormer has 8,681 false positives on the median-prevalence tile despite the lowest district FPR.'],
['kohistan','Kohistan has stronger overlap and localized misses','MFF+SE leads on district mean IoU. SegFormer detects zero reference Forest pixels on the high-disagreement tile.','On the median-prevalence tile MFF+SE missed 1,785 Forest pixels and added 8,738 false Forest predictions. SegFormer adds fewer false positives but misses more Forest. The high-disagreement tile shows a complete Forest miss for SegFormer.']
]){
const s=slide(title,'Track B · qualitative audit',sub,'Matched stitched prediction maps · qualitative_example_counts.csv',cue);
await picture(s,'09_matched_'+k,64,190,1152,432);
}
{
const s=slide('Boundary omissions persist across all five recipes','Track B · spatial error audit','Forest recall at cutoff 0.50 on mixed-class tiles · means over three seeds · boundary / interior', 'qualitative_strata_by_run.csv · identical reference support');
const rowsBy=(k,n,z)=>d.strata.filter(x=>x.district===k&&x.architecture===n&&x.stratum===z&&x.policy==='default');
table(s,[['Architecture',...districts.map(k=>pretty[k])],...names.map(n=>[
pretty[n],...districts.map(k=>['boundary','interior'].map(z=>pct(mean(rowsBy(k,n,z),'recall'))).join(' / '))
])],[290,280,290,292],208,340);
txt(s,'Boundary recall is lower in every district–recipe mean. In Karak, substantial Forest omission remains in the interior.',64,563,1148,63,22,C.ink,true);
notes(s,'Distance measures proximity to the opposite valid reference class inside a tile, with a three-pixel band. Boundary and interior estimates describe mixed-class tiles. The pattern is descriptive and does not establish label accuracy or the cause of the errors.','qualitative_strata_by_run.csv; qualitative_audit.py.');
}
{
const s=slide('An external forest product also misses the target','Track B · external evidence','ForTy/GVFT · 8,190 resolved sites in nine geographic zones · cutoff calibrated on other zones', 'Track B external ForTy/GVFT operating_points.csv · doi.org/10.1038/s41597-026-08299-5');
const g=d.external.filter(x=>x.weight==='equal');
bars(s,'Realized FPR by held zone',g.map(x=>x.zone),[{name:'Realized FPR',values:g.map(x=>x.achieved_fpr),fill:C.blue},{name:'Target FPR',values:g.map(()=>.05),fill:C.orange}],pos(64,193,1152,368),.1);
txt(s,'Six of nine zones exceeded the 5% target. An area-weighted sensitivity found four exceedances.',64,569,1150,53,22,C.ink,true);
notes(s,'The external dataset uses independent public score and reference artifacts with different soil, imagery, product definitions and sampling. This is external corroboration for threshold transport, not an evaluation of an AFW checkpoint or validation of the proposed adaptation.','research/09_track_b/external-forty-gvft/protocol.md and operating_points.csv.');
}
{
const s=slide('A bounded adaptive threshold is the proposed method','Proposal','Estimate a usable target cutoff from a small, separate local calibration sample and quantify how much headroom it recovers.', 'Proposed method · motivated by Track A baselines and Track B holdouts');
flow(s,[['1. Fit remotely','Fit a pooled operating point from development geographies.'],['2. Estimate locally','Use labeled local calibration sources to estimate the negative-score tail.'],['3. Limit the update','Shrink or fall back to the pooled cutoff when local evidence is weak.'],['4. Evaluate once','Apply to separate held sources. Compare recall and realized FPR.']],229);
txt(s,'Compare against equal-information pooling and local fitting. Success means higher recall under the same realized FPR cap.',64,481,1152,96,25,C.teal,true);
}
{
const s=slide('Higher recall came with more false positives','Track A · follow-up results',
'45 frozen checkpoints · four local labeled tiles · thresholds tested on separate held tiles',
'Track A follow-up report · research/08_track_a/followup/REPORT.md',
'Discuss Karak first. Its pooled threshold leaves most of the false-positive budget unused. The safeguard gains at least two recall points and stays within the 5% cap in 71 of 150 Karak settings, while increasing FPR relative to pooling. All 450 settings share tiles within their districts.');
table(s,[['Held district','Pooled recall / realized FPR','Adaptive recall / realized FPR'],
['Karak','16.58% / 0.53%','44.92% / 5.19%'],
['Hangu','27.57% / 2.93%','40.97% / 7.47%'],
['Kohistan','45.56% / 3.90%','49.21% / 6.05%']],[260,446,446],211,236);
txt(s,'The adaptive rule exceeded the cap in 60.7% of settings versus 6.9% for pooling.',64,476,1152,50,24,C.ink,true);
txt(s,'0 of 450 settings gained ≥2 pp recall while staying within 5% FPR and avoiding an FPR increase versus pooling.',64,536,1152,65,22,C.muted);
}
{
const s=slide('Tracks A and B are the paper’s core','Roadmap','Use low recall ceilings to decide whether Tracks C or D could explain additional failures.','Research direction update · Track A report · Track B provenance audit');
flow(s,[['A · Recoverability','Measure headroom and test local-label baselines. Evaluate one bounded adaptation.'],['B · Geography','All 45 fits complete. Report district-level effects and provenance limits.'],['C · Spectral value','Test whether matched RGB/MS scores improve the ceiling where thresholds stall.'],['D · Complementarity','Test lightweight fusion against averaging with matched information and cost.']],223);
txt(s,'A → B establishes the main result. C and D are conditional follow-ups that can proceed in parallel once data support is verified.',64,480,1152,95,23,C.ink,true);
}
{
const s=slide('Proposed IGARSS paper and faculty decisions','Manuscript','Regional Recoverability and Geographic Adaptation in Multispectral Forest Segmentation','Target venue · IEEE IGARSS 2027 · Track A and Track B results');
rows(s,[['Claim supported by current evidence','A transferred cutoff and a frozen-score ceiling reveal different geographic failures under a common FPR cap.'],
['Evidence needed for a method contribution','Show a recall gain versus equal-information pooling on independent sources while controlling realized FPR.'],
['Faculty decision points','Choose a held-source design within the existing data, an operational FPR target and a local labeling budget.']]);
}
{
const s=slide('How to read the reported numbers','Appendix','Keep the archive, district holdouts and external product separate when interpreting the tables.','Project source index · Paths are relative to the AI Forest Watch repository');
rows(s,[['Historical evidence','research/01_experiment_registry/experiment_registry.md · Docs/55–56 · research/06_hypothesis_validation/'],
['Track A and qualitative exhibits','research/08_track_a/track_a_report.md · research/09_track_b/results_portfolio/'],
['Track B and external verification','research/09_track_b/overnight-district-pilot/ · research/09_track_b/external-forty-gvft/'],
['Aggregation','District–seed means are descriptive. Seeds share geographic support. The three districts are the pilot’s geographic units.']],193);
}

const pptx=await PresentationFile.exportPptx(p);
await pptx.save(path.join(out,'AI_Forest_Watch_IGARSS_2027_Track_A_Followup.pptx'));
const preview=path.join(here,'deck_preview_followup');await fs.mkdir(preview,{recursive:true});
for(const [i,s] of p.slides.items.entries()){
  const png=await p.export({slide:s,format:'png',scale:1});
  await fs.writeFile(path.join(preview,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));
}
