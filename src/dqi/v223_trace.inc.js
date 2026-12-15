// Append to v223_direct.js in the same lexical scope. No changes to that file.
function trace(a,bits) {
  let r=0;
  for(let i=0;i<bits;i++,a=square(a)) r^=a;
  return r;
}
// Find the trace-dual of each coefficient functional in the official basis.
const dual=[];
for(let a=0;a<4096;a++) {
  const idx=range(12).reduce((m,i)=>m|(trace(mul(a,1<<i),12)<<i),0);
  check(!Object.hasOwn(dual,idx));
  dual[idx]=a;
}
// q[0]=denominator, q[6]=numerator times classical mask dual.
// q[1..3] hold two norms and a GF8 inverse. q[4..5] hold
// successive relative trace numerators. A zero denominator maps to zero.
const fused=ops.filter(([out])=>out<=3);
for(const [k,a,b,out] of [[6,6,0,4],[3,4,1,5]]) {
  for(const [x,y,z] of tensor(k)) {
    fused.push([out,z,a,x,b,y<<k],[out,z,a,x<<k,b,y]);
  }
}
const undoFused=fused.slice().reverse();
const dualRows=range(3).map(i=>range(3).reduce((m,j)=>
  m|(trace(mul(cols[i],cols[j]),3)<<j),0));
function folded(d,b,n,m) {
  const q=[pack[b],0,0,0,0,0,pack[mul(n,dual[m])]];
  const flag=Array(11).fill(0);
  run(q,fused);
  ladder(flag,d,false);
  let phase=0;
  for(let i=0;i<3;i++) phase^=flag[10]&(q[3]>>i)&parity(q[5]&dualRows[i]);
  ladder(flag,d,true);
  run(q,undoFused);
  check(q[0]===pack[b] && q[6]===pack[mul(n,dual[m])]);
  check(!q.slice(1,6).some(Boolean) && !flag.some(Boolean));
  return phase;
}
for(let i=0;i<4096;i++) {
  for(let j=0;j<12;j++){
    const n=1<<j,m=(i*797+j*419+1)&4095;
    check(folded(0,i,n,m)===parity(m&mul(n,pow(i,4094))));
    check(folded(i,1,n,n)===Number(i===0));
  }
}
const scalarT=2*fused.filter(g=>g[4]!==null).length+22+3;
console.log(JSON.stringify({scalarT,checks:4096*24,scanClean:32,minimumScanWidth:884,
  projectedFullStatic:keyT+4026*scalarT,official:null},null,2));
