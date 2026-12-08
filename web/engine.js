export const DAYS = ['segunda-feira','terça-feira','quarta-feira','quinta-feira','sexta-feira','sábado','domingo'];
export const MONTHS = ['janeiro','fevereiro','março','abril','maio','junho','julho','agosto','setembro','outubro','novembro','dezembro'];
export const HOURS = ['00h às 06h','06h às 10h','10h às 14h','14h às 18h','18h às 22h','22h às 24h'];
export const LABELS = ['regional','mês','dia da semana','faixa de horário'];
export function validInput(x) {
  return Array.isArray(x) && x.length === 4 && x.every((v,i) => Number.isInteger(v) && v >= 0 && v < [9,12,7,6][i]);
}
export function indexOf(x) {
  if (!validInput(x)) throw new Error('Selecione quatro opções válidas.');
  return ((x[0]*12+x[1])*7+x[2])*6+x[3];
}
export function band(value, thresholds) {
  if (!Number.isFinite(value) || value < 0) throw new Error('Previsão inválida.');
  return value <= thresholds[0] ? 0 : value <= thresholds[1] ? 1 : 2;
}
export function validateModel(m) {
  if (m?.schema_version !== 1 || !['random_forest','baseline','lookup_random_forest','lookup_baseline'].includes(m.kind) ||
      m.regions?.length !== 9 || m.records?.length !== 4536 || !Array.isArray(m.trees) ||
      m.bins?.length !== 6 || m.bins[0][0] !== 0 || m.bins[5][1] !== 24 || m.bins.some((b,i)=>b.length!==2||!b.every(Number.isInteger)||b[0]>=b[1]||(i>0&&b[0]!==m.bins[i-1][1])) ||
      m.thresholds?.length !== 2 || !m.thresholds.every(Number.isFinite) || m.thresholds[0] > m.thresholds[1] || !validInput(m.reference)) {
    throw new Error('Arquivo de modelo inválido ou incompatível.');
  }
  m.records.forEach((r,i) => {
    if (indexOf(r.x) !== i || !Number.isFinite(r.value) || r.value < 0) throw new Error('Tabela de referência inválida.');
  });
  if (m.kind === 'random_forest' && !m.trees.length) throw new Error('Floresta ausente.');
  m.trees.forEach(t => {
    const n=t.value?.length;
    if (!n || ['left','right','feature','threshold'].some(k => t[k]?.length !== n)) throw new Error('Árvore inválida.');
    t.value.forEach((v,i) => {
      if (!Number.isFinite(v) || v < 0 || !Number.isFinite(t.threshold[i])) throw new Error('Nó inválido.');
      if(t.left[i] !== -1 && (!Number.isInteger(t.feature[i]) || t.feature[i] < 0 || t.feature[i] >= 34 || ![t.left[i],t.right[i]].every(c=>Number.isInteger(c)&&c>i&&c<n))) throw new Error('Referência de árvore inválida.');
    });
  });
  return m;
}
export function predict(m,x) {
  const idx=indexOf(x);
  if(m.kind !== 'random_forest') return m.records[idx].value;
  const encoded=new Array(34).fill(0);
  [0,9,21,28].forEach((offset,i)=>{encoded[offset+x[i]]=1;});
  const value=m.trees.reduce((sum,t)=>{
    let node=0;
    while(t.left[node] !== -1) node=encoded[t.feature[node]] <= t.threshold[node] ? t.left[node] : t.right[node];
    return sum+t.value[node];
  },0)/m.trees.length;
  if (!Number.isFinite(value) || value < 0) throw new Error('Não foi possível calcular uma previsão válida.');
  return value;
}
export function explain(m,x) {
  const value=predict(m,x);
  return x.map((_,i)=>{
    const altered=[...x]; altered[i]=m.reference[i];
    return {feature:i,delta:value-predict(m,altered)};
  }).sort((a,b)=>Math.abs(b.delta)-Math.abs(a.delta)||a.feature-b.feature).slice(0,2);
}
export function ranking(m,x) {
  return m.regions.map((name,i)=>{
    const input=[...x];input[0]=i;return {name,regional:i,value:predict(m,input)};
  }).sort((a,b)=>b.value-a.value||a.regional-b.regional);
}
export function fromQuery(search) {
  const params=new URLSearchParams(search),keys=['regional','mes','dia','faixa'];
  if (!params.size) return {x:[1,10,4,4],invalid:false};
  if (params.size !== 4 || keys.some(k=>!params.has(k)||params.getAll(k).length!==1||!/^\d+$/.test(params.get(k)))) return {x:[1,10,4,4],invalid:true};
  const x=keys.map(k=>Number(params.get(k)));
  return validInput(x) ? {x,invalid:false} : {x:[1,10,4,4],invalid:true};
}
export function shareQuery(x) {
  indexOf(x);return new URLSearchParams(['regional','mes','dia','faixa'].map((k,i)=>[k,String(x[i])])).toString();
}
