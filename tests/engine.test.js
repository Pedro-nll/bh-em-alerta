import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import crypto from 'node:crypto';
import {performance} from 'node:perf_hooks';
import {validInput,indexOf,validateModel,predict,band,explain,ranking,fromQuery,shareQuery} from '../web/engine.js';
const read=p=>JSON.parse(fs.readFileSync(new URL(p,import.meta.url),'utf8'));
const m=read('../web/assets/model.json'),card=read('../web/assets/model_card.json');
const predictions=read('../reports/python_predictions.json');
test('Contrato e integridade SHA-256 do artefato',()=>{
  assert.equal(validateModel(m),m);
  assert.equal(crypto.createHash('sha256').update(fs.readFileSync(new URL('../web/assets/model.json',import.meta.url))).digest('hex'),card.model_sha256);
});
test('Paridade Python × JavaScript nas 4.536 combinações',()=>{
  let max=0;
  m.records.forEach((r,i)=>{const p=predict(m,r.x);assert.ok(Number.isFinite(p)&&p>=0);max=Math.max(max,Math.abs(p-predictions[i]));assert.equal(band(p,m.thresholds),band(predictions[i],m.thresholds));});
  assert.ok(max<=1e-6,`Erro máximo ${max}`);
});
test('Explicação nas 4.536 consultas contra oráculo Python pré-calculado',()=>{
  m.records.forEach((r,i)=>{
    const expected=r.x.map((_,f)=>{const altered=[...r.x];altered[f]=m.reference[f];return {feature:f,delta:predictions[i]-predictions[indexOf(altered)]};}).sort((a,b)=>Math.abs(b.delta)-Math.abs(a.delta)||a.feature-b.feature).slice(0,2);
    const actual=explain(m,r.x);actual.forEach((f,j)=>{assert.equal(f.feature,expected[j].feature);assert.ok(Math.abs(f.delta-expected[j].delta)<=1e-6);});
  });
});
test('Limites de faixas, empates e valores inválidos',()=>{
  assert.deepEqual([0,.25,.25+1e-9,.75,.75+1e-9].map(v=>band(v,[.25,.75])),[0,0,1,1,2]);
  assert.equal(band(0,[0,0]),0);assert.equal(band(.1,[0,0]),2);
  for(const v of [NaN,Infinity,-1])assert.throws(()=>band(v,m.thresholds));
});
test('Entradas inválidas nunca geram previsões',()=>{
  for(const x of [[],[0,0,0],[9,0,0,0],[1,12,0,0],[1,0,7,0],[1,0,0,6],[1,0,0,.5],[1,0,0,NaN]]){
    assert.equal(validInput(x),false);assert.throws(()=>predict(m,x));
  }
});
test('Parâmetros de URL válidos, incompletos, extras, duplicados e fora do domínio',()=>{
  assert.equal(fromQuery('').invalid,false);
  for(const q of ['?regional=xyz','?regional=9&mes=0&dia=0&faixa=0','?regional=1&mes=0&dia=0&faixa=0&extra=1','?regional=1&regional=2&mes=0&dia=0&faixa=0'])assert.equal(fromQuery(q).invalid,true);
  for(const r of m.records)assert.deepEqual(fromQuery(shareQuery(r.x)).x,r.x);
});
test('Ranking ordenado, sem omissões e com igualdade com consultas individuais',()=>{
  for(let month=0;month<12;month++)for(let day=0;day<7;day++)for(let hour=0;hour<6;hour++){
    const rows=ranking(m,[0,month,day,hour]);assert.equal(new Set(rows.map(r=>r.regional)).size,9);
    rows.forEach((r,i)=>{assert.equal(r.value,predict(m,[r.regional,month,day,hour]));if(i)assert.ok(rows[i-1].value>=r.value);});
  }
});
test('Artefatos corrompidos, incompatíveis ou truncados são rejeitados',()=>{
  for(const mutate of [x=>{x.schema_version=99;},x=>{x.records.pop();},x=>{x.thresholds=[2,1];},x=>{x.records[0].value=-1;},x=>{x.trees=[];},x=>{x.trees[0].left[0]=0;}]){
    const bad=structuredClone(m);mutate(bad);assert.throws(()=>validateModel(bad));
  }
});
test('Inferência determinística e desempenho do núcleo em 50 consultas',()=>{
  const samples=[];
  for(let i=0;i<50;i++){
    const x=m.records[i*83].x;const start=performance.now();const a=predict(m,x);explain(m,x);const end=performance.now();
    assert.equal(a,predict(m,x));samples.push(end-start);
  }
  const mean=samples.reduce((a,b)=>a+b)/samples.length;assert.ok(mean<=300);
  fs.writeFileSync(new URL('../reports/node_performance.json',import.meta.url),JSON.stringify({ambiente:'Node.js, núcleo de inferência; não é medição de interface ou Android',consultas:50,media_ms:mean,max_ms:Math.max(...samples)},null,2));
});
