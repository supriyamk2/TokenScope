'use strict';
const $=id=>document.getElementById(id);
const variant=$('variant'), year=$('year'), sort=$('sort');
const data=window.TOKENSCOPE_DATA;
let selected=9;
const fmt=n=>n.toFixed(3);
const signed=n=>(n>0?'+':'')+fmt(n);
const values=()=>data[variant.value][year.value];
function details(){
 const r=values(), [patched,delta]=r.layers[selected];
 $('detail').textContent='Layer '+selected+': the score moved from '+fmt(r.clean)+' to '+fmt(patched)+' (original minus patched: '+signed(delta)+').';
 for(const b of $('bars').children)b.setAttribute('aria-pressed',String(+b.dataset.layer===selected));
}
function render(){
 const r=values(), y=1700+Number(year.value), west=variant.value==='writeup';
 $('yearValue').textContent=y;
 year.setAttribute('aria-valuetext',String(y));
 const m=document.createElement('mark');m.textContent=y;
 $('prompt').replaceChildren(west?'The war lasted from the year ':'[BOS] The war lasted from the year ',m,west?' to 17…':' to the year 17…');
 $('clean').textContent=fmt(r.clean);$('donor').textContent=fmt(r.donor);$('sharp').textContent=fmt(r.sharp);
 const max=Math.max(.01,Math.ceil(10*Math.max(...r.layers.map(x=>Math.abs(x[1]))))/10);
 $('lowAxis').textContent='−'+max.toFixed(2);$('highAxis').textContent='+'+max.toFixed(2);
 const indexes=r.layers.map((_,i)=>i);
 if(sort.value==='impact')indexes.sort((a,b)=>Math.abs(r.layers[b][1])-Math.abs(r.layers[a][1]));
 $('bars').replaceChildren(...indexes.map(i=>{
   const d=r.layers[i][1], b=document.createElement('button');
   b.className='row';b.type='button';b.dataset.layer=i;
   const name=document.createElement('span'), track=document.createElement('span'), fill=document.createElement('span'), amount=document.createElement('span');
   name.textContent='MLP '+i;track.className='track';track.setAttribute('aria-hidden','true');
   fill.className='fill'+(d<0?' neg':''); fill.style.width=Math.abs(d)/max*50+'%';fill.style.left=(50+Math.min(0,d/max*50))+'%';track.append(fill);
   amount.textContent=signed(d);b.append(name,track,amount);
   b.addEventListener('click',()=>{selected=i;details();});return b;
 }));
 details();
}
variant.addEventListener('change',render);year.addEventListener('input',render);sort.addEventListener('change',render);
$('download').addEventListener('click',()=>{
 const r=values(), y=1700+Number(year.value), v=variant.value;
 const rows=[['template','start_year','layer','original_score','patched_score','original_minus_patched','donor_score','cutoff_sharpness'],...r.layers.map(([p,d],i)=>[v,y,i,r.clean,p,d,r.donor,r.sharp])];
 const url=URL.createObjectURL(new Blob([rows.map(x=>x.join(',')).join('\n')+'\n'],{type:'text/csv'}));
 const a=document.createElement('a');a.href=url;a.download='tokenscope-'+v+'-'+y+'.csv';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
});
render();

function renderSummary(){
 const summarize=template=>Array.from({length:12},(_,i)=>{
  const draws=Object.values(template);
  return [i,draws.reduce((sum,r)=>sum+Math.abs(r.layers[i][1]),0)/draws.length];
 }).sort((a,b)=>b[1]-a[1]||a[0]-b[0]);
 const left=summarize(data.writeup),right=summarize(data.published);
 const rightRank=new Map(right.map(([i,mean],rank)=>[i,[mean,rank+1]]));
 $('topLayers').textContent=left.slice(0,4).map(x=>x[0]).join(', ').replace(/, ([^,]+)$/,' and $1');
 $('summaryRows').replaceChildren(...left.map(([layer,mean],idx)=>{
  const tr=document.createElement('tr'), h=document.createElement('th');
  h.scope='row';h.textContent='MLP '+layer;tr.append(h);
  for(const [value,rank] of [[mean,idx+1],rightRank.get(layer)]){
   const td=document.createElement('td'), level=document.createElement('span'), score=document.createElement('strong');
   score.textContent=fmt(value);level.textContent='Rank '+rank;td.append(score,level);tr.append(td);
  }
  return tr;
 }));
}
renderSummary();
