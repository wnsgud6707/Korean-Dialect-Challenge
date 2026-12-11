const fs=require('fs');
const assert=require('assert');
const html=fs.readFileSync('site/dist/index.html','utf8');
const report=JSON.parse(fs.readFileSync(process.argv[2]||'data/basic_translation_test_20261203/results.json','utf8'));
const js=html.match(/<script>([\s\S]*?)<\/script>/)[1];
new Function(js);
const relevant=js.slice(js.indexOf('const scores='),js.indexOf("document.querySelectorAll('[data-track]')"));
const nodes={};
const document={getElementById:id=>nodes[id]??(nodes[id]={value:id==='region-model'?'phrase_rules':'public',addEventListener(){}})};
new Function('document','report','assert',relevant+`
for(const split of ['public','hidden']){
 document.getElementById('score-split').value=split;
 for(const mode of ['classification','standardization']){
  track=mode;renderScores();
  const body=document.getElementById('score-body').innerHTML;
  assert.equal((body.match(/<tr>/g)||[]).length,mode==='classification'?1:Object.keys(report.splits[split]).length);
  if(mode==='classification')assert(body.includes(scores[split].f1+'%'));
  else{
   assert(!body.includes('%'));
   let last=-1;
   for(const [kind,v] of Object.entries(report.splits[split]).sort((a,b)=>b[1].bleu-a[1].bleu)){
    const pos=body.indexOf('<td>'+translationNames[kind]+'<');assert(pos>last);last=pos;
    assert(body.includes(v.bleu.toFixed(2)));assert(body.includes(v.bleurt.toFixed(4)));
   }
  }
 }
 for(const kind of Object.keys(report.splits[split])){
  document.getElementById('region-model').value=kind;renderScores();
  const body=document.getElementById('region-body').innerHTML;
  assert.equal((body.match(/<tr>/g)||[]).length,5);
  for(const region of Object.values(report.splits[split][kind].per_region)){
   assert(body.includes(region.bleu.toFixed(2)));assert(body.includes(region.bleurt.toFixed(4)));
  }
 }
}`)(document,report,assert);
assert(!html.includes('id="basic-model-comparison"'));
assert(!html.includes('새 두 모델의 Test 평가는 아직'));
assert(!html.includes('새 변환 모델의 Validation 비교는'));
assert.equal(html,fs.readFileSync('submission/Team_박준형_202020733.html','utf8'));
const ids=[...html.matchAll(/\bid="([^"]+)"/g)].map(x=>x[1]);assert.equal(ids.length,new Set(ids).size);
console.log('PASS: all Test scores and rankings, classification unchanged, all model/region selections, no Validation panel, identical HTML copies.');
