const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(__dirname+'/affine.html','utf8');
const read=id=>html.split('<script id="'+id+'"')[1].split('>').slice(1).join('>').split('</script>')[0];
vm.runInThisContext(read('ops'));
const p=affRead(JSON.parse(read('data')));
const r=JSON.parse(fs.readFileSync(__dirname+'/affine_expected.json','utf8'));
let count=0,maxInverse=0,maxDistance=0,maxInput=0,maxChanged=0,tieCases=0,equalSlots=0;
for(let i=0;i<8;i++)for(const edit of ['donor','strip'])for(const fmt of ['fp16','int8'])for(const mode of ['nearest','measured','actual']){
  const v=affTrial(p,i,fmt,mode,edit);
  const x=r[fmt+'_'+(mode==='nearest'?mode:mode+'_pair')];
  const d=Math.abs(x.h[i]-v.h);
  maxInverse=Math.max(maxInverse,d);
  maxDistance=Math.max(maxDistance,Math.abs(x[edit+'_error'][i]-v.distance));
  maxInput=Math.max(maxInput,Math.abs(v.input-x.dist[i]));
  maxChanged=Math.max(maxChanged,Math.abs(v.count-x.changed[i]));
  assert.equal(v.reference,r.direct[edit][i]);assert.equal(v.neighbor,x[edit+'_neighbor'][i]);
  // Check row-level differences exactly. Distinct endpoint choices must be
  // explainable by an exchange of equal weighted steps with opposite signs.
  const bits=Buffer.from(x.flip[i],'base64'),edges=affBracket(v.x,fmt,p.w).a;
  const py=Float64Array.from(edges,(e,j)=>{
    if(!(bits[j>>>3]&(1<<(j&7))))return e.near;
    return e.near===e.lo?e.hi:e.lo;
  });
  const drift=new Map();
  for(let j=0;j<v.q.length;j++){
    const a=edges[j];
    assert.ok(a.hi===v.q[j]||a.lo===v.q[j]);
    if(v.q[j]===py[j]){equalSlots++;continue}
    const k=String(Math.abs(p.gain[j]))+' / '+String(Math.abs(a.hi-a.lo));
    const delta=v.q[j]===a.hi?1:-1;
    drift.set(k,(drift.get(k)||0)+delta);
  }
  if(drift.size)tieCases++;
  for(const [k,value] of drift)assert.equal(value,0,'Unexpected weighted endpoint difference for '+i+' '+edit+' '+fmt+' '+mode+' '+k);
  // Replaying the exact Python endpoints in JavaScript must reproduce all statistics.
  const gain=edit==='donor'?p.donor_gain:new Float64Array(384).fill(1);
  const bias=edit==='donor'?p.donor_bias:new Float64Array(384);
  const trial=affRewrite(py,p.w,p.B,p.gain,p.bias,gain,bias);
  assert.ok(Math.abs(trial.h-x.h[i])<1e-10);
  assert.ok(Math.abs(affDiff(py,v.x)-x.dist[i])<1e-10);
  assert.ok(Math.abs(affDiff(trial.y,p[edit].slice((256+i)*384,(257+i)*384))-x[edit+'_error'][i])<1e-10);
  assert.equal(affSearch(trial.y,p[edit]),v.neighbor);
  count++;
}
const out={count,maxInverse,maxDistance,maxInput,maxChanged,tieCases,equalSlots,totalSlots:count*384};
console.log(JSON.stringify(out));assert.equal(count,96);
assert.ok(maxInverse<1e-10);
fs.writeFileSync(__dirname+'/affine_checks.json',JSON.stringify(out,null,2)+'\n');
