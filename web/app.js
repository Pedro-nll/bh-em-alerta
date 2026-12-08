import {DAYS,MONTHS,HOURS,LABELS,validInput,validateModel,predict,band,indexOf,explain,ranking,fromQuery,shareQuery} from './engine.js';
const $=id=>document.getElementById(id),number=(n,d=1)=>n.toLocaleString('pt-BR',{minimumFractionDigits:d,maximumFractionDigits:d});
const names=['Baixa','Média','Alta'],symbols=['○','◇','△'];
let model,card,metrics,limits,lastInput;
function putOptions(id,labels,value){$(id).replaceChildren(...labels.map((text,i)=>{const o=document.createElement('option');o.value=i;o.textContent=text;return o;}));$(id).value=value;}
function input(){return ['regional','mes','dia','faixa'].map(id=>Number($(id).value));}
function labelValue(i,v){return [model.regions,MONTHS,DAYS,HOURS][i][v];}
function render(x){
  if(!validInput(x)) throw new Error('Escolha quatro opções válidas.');
  const value=predict(model,x),attention=band(value,model.thresholds),rows=ranking(model,x);
  lastInput=[...x];
  $('result-heading').textContent=model.regions[x[0]];
  $('selection').textContent=`${DAYS[x[2]]} · ${MONTHS[x[1]]} · ${HOURS[x[3]]}`;
  $('band').className=`badge level-${attention}`;$('band').textContent=`${symbols[attention]} Atenção ${names[attention].toLowerCase()}`;
  $('estimate').textContent=number(value);
  $('unit').textContent=`Sinistros com vítima, em média, por ${DAYS[x[2]]} de ${MONTHS[x[1]]}, das ${HOURS[x[3]]}, nesta regional.`;
  const mean=rows.reduce((s,r)=>s+r.value,0)/9;
  $('comparison').textContent=mean>0 ? `${number(value/mean)}× a média estimada das nove regionais no mesmo dia, mês e horário (${number(mean)}).` : 'Média estimada das regionais igual a zero neste recorte; razão indisponível.';
  const factors=explain(model,x).map(f=>`${LABELS[f.feature]} (${labelValue(f.feature,x[f.feature])}) ${f.delta>0?'eleva':f.delta<0?'reduz':'mantém'} a estimativa em ${number(Math.abs(f.delta),2)} frente à referência ${labelValue(f.feature,model.reference[f.feature])}`).join('; ');
  const type=model.records[indexOf(x)].tipo;
  $('explanation').textContent=`Na comparação do modelo: ${factors}. ${type ? `Tipo mais frequente no histórico de treino deste recorte: ${type.toLowerCase()}.` : 'Sem registros suficientes para indicar o tipo mais frequente neste recorte.'} Essas diferenças descrevem associações e não causas.`;
  const max=Math.max(...rows.map(r=>r.value),1e-12);
  $('ranking').replaceChildren(...rows.map((r,i)=>{
    const li=document.createElement('li');li.className=r.regional===x[0]?'selected':'';
    const rank=document.createElement('span');rank.className='rank-index';rank.textContent=String(i+1).padStart(2,'0');
    const name=document.createElement('span');name.className='rank-name';name.textContent=r.name+(r.regional===x[0]?' *':'');
    const track=document.createElement('span');track.className='rank-track';track.setAttribute('aria-hidden','true');
    const fill=document.createElement('span');fill.className='rank-fill';fill.style.width=`${100*r.value/max}%`;track.append(fill);
    const val=document.createElement('span');val.className='rank-value';val.textContent=number(r.value);
    const b=document.createElement('span');b.className=`badge level-${band(r.value,model.thresholds)}`;b.textContent=names[band(r.value,model.thresholds)][0];b.title=`Atenção ${names[band(r.value,model.thresholds)].toLowerCase()}`;
    li.append(rank,name,track,val,b);return li;
  }));
  $('heatmap-caption').textContent=`${model.regions[x[0]]} · ${MONTHS[x[1]]} · média de sinistros por dia e faixa`;
  $('heatmap').querySelector('tbody').replaceChildren(...DAYS.map((day,d)=>{
    const tr=document.createElement('tr'),th=document.createElement('th');th.scope='row';th.textContent=day.slice(0,3);tr.append(th);
    HOURS.forEach((hour,h)=>{const td=document.createElement('td'),v=predict(model,[x[0],x[1],d,h]),b=band(v,model.thresholds);td.className=`level-${b}`;td.textContent=`${number(v)} ${names[b][0]}`;td.setAttribute('aria-label',`${day}, ${hour}: ${number(v)}, atenção ${names[b].toLowerCase()}`);tr.append(td);});return tr;
  }));
  $('share-status').textContent='';
}
function about(){
  $('period-stat').textContent=`${card.quality.inicio.slice(0,4)}–${card.quality.fim.slice(0,4)}`;
  $('version').textContent=`Versão ${card.version} · ${card.trained_at.split('-').reverse().join('/')}`;
  $('model-info').textContent=`Preditor utilizado: ${card.selected==='random_forest'?'Random Forest (floresta de árvores de regressão)':'média histórica (baseline)'}. Treino: ${card.train_period.join(' a ')}. Dados: ${card.quality.inicio} a ${card.quality.fim}; ${number(card.quality.sinistros_no_periodo,0)} registros válidos. O modelo avaliado foi preservado sem reentreinar com os meses de teste.`;
  const featureNames={regional:'regional',mes:'mês',dia:'dia da semana',faixa:'faixa de horário'};
  $('importance-info').textContent=`Importância global na Random Forest: ${[...card.importance_random_forest].sort((a,b)=>b.aumento_mae-a.aumento_mae).map(v=>`${featureNames[v.variavel]} (+${number(v.aumento_mae,3)} de MAE)`).join('; ')}. Medimos quanto o erro aumenta ao embaralhar cada variável no teste; isso não demonstra causalidade.`;
  $('test-period').textContent=`Teste reservado: ${card.test_period.join(' a ')}. Treinamento reproduzível com semente ${card.seed}.`;
  $('metrics').querySelector('tbody').replaceChildren(...Object.entries(metrics.models).map(([key,m])=>{
    const tr=document.createElement('tr');const th=document.createElement('th');th.scope='row';th.textContent=(key==='random_forest'?'Random Forest':'Média histórica')+(key===card.selected?' *':'');tr.append(th);
    [number(m.mae,3),number(m.rmse,3),`${number(100*m.acerto_faixas)}%`].forEach(text=>{const td=document.createElement('td');td.textContent=text;tr.append(td);});return tr;
  }));
  $('threshold-info').textContent=`Cortes do treino: baixa até ${number(model.thresholds[0],3)}; média acima desse valor e até ${number(model.thresholds[1],3)}; alta acima do segundo corte. * Preditor com menor MAE no teste.`;
  $('limitations').replaceChildren(...['O sistema não substitui órgãos de trânsito ou de emergência.',...limits.avisos].map(text=>{const li=document.createElement('li');li.textContent=text;return li;}));
  $('disparities').replaceChildren(...(limits.disparidades.length?limits.disparidades.map(g=>`${g.dimensao==='regional'?model.regions[g.grupo]:HOURS[g.grupo]}: MAE ${number(g.mae,3)} (${number(g.mae/metrics.models[card.selected].mae)}× o erro global).`):['Nenhum grupo excedeu o limiar nesta avaliação.']).map(text=>{const li=document.createElement('li');li.textContent=text;return li;}));
}
async function load(){
  $('error').hidden=true;$('load-status').hidden=false;$('consult').disabled=true;$('share').disabled=true;
  try{
    const paths=['model.json','model_card.json','metrics.json','limitacoes.json'];
    const responses=await Promise.all(paths.map(p=>fetch(`assets/${p}`,{cache:'no-cache'})));
    if(responses.some(r=>!r.ok)) throw new Error('Não conseguimos carregar os arquivos do modelo.');
    const texts=await Promise.all(responses.map(r=>r.text()));
    [model,card,metrics,limits]=texts.map(t=>JSON.parse(t));validateModel(model);
    HOURS.splice(0,6,...model.bins.map(([a,b])=>`${String(a).padStart(2,'0')}h às ${String(b).padStart(2,'0')}h`));
    $('heatmap').querySelectorAll('thead th').forEach((th,i)=>{if(i){const [a,b]=model.bins[i-1];th.textContent=`${String(a).padStart(2,'0')}–${String(b).padStart(2,'0')}h`;}});
    if([card.version,metrics.version,limits.version].some(v=>v!==model.version)) throw new Error('Os arquivos pertencem a versões diferentes.');
    if(!crypto.subtle) throw new Error('Abra por HTTPS ou localhost para conferir a integridade do modelo.');
    const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(texts[0])))).map(b=>b.toString(16).padStart(2,'0')).join('');
    if(hash!==card.model_sha256) throw new Error('O arquivo do modelo falhou na verificação de integridade.');
    const query=fromQuery(location.search);$('query-warning').hidden=!query.invalid;
    ['regional','mes','dia','faixa'].forEach((id,i)=>{putOptions(id,[model.regions,MONTHS,DAYS,HOURS][i],query.x[i]);$(id).disabled=false;});
    about();render(query.x);$('consult').disabled=false;$('share').disabled=false;$('load-status').hidden=true;
  }catch(e){
    model=null;lastInput=null;['regional','mes','dia','faixa'].forEach(id=>{$(id).disabled=true;});
    const detail=e instanceof SyntaxError ? 'Um arquivo está incompleto ou corrompido.' : e instanceof TypeError ? 'Verifique a conexão e tente novamente.' : e.message;
    $('error-message').textContent=`Não foi possível disponibilizar as estimativas. ${detail} Tente carregar novamente.`;
    $('error').hidden=false;$('load-status').hidden=true;$('estimate').textContent='—';$('band').textContent='Modelo indisponível';
  }
}
$('query-form').addEventListener('submit',event=>{event.preventDefault();try{if(model)render(input());}catch(e){$('error-message').textContent=e.message;$('error').hidden=false;}});
$('retry').addEventListener('click',load);
$('share').addEventListener('click',async()=>{if(!lastInput)return;const url=new URL(location.href);url.search=shareQuery(lastInput);url.hash='consulta';try{await navigator.clipboard.writeText(url.href);$('share-status').textContent='Link copiado. Ele contém apenas os quatro filtros.';}catch{$('share-status').textContent=`Copie este link: ${url.href}`;}});
load();
