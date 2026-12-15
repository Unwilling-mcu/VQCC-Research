// V223. Original restricted Toffoli phase generator. Run with Node >=18.
// Public D,N contract and modulus from Syed Asad Ali's Apache-2.0 decoder,
// V218 capsule model.py and fusion_hook.py. No upstream implementation copied.
"use strict";
function check(ok) { if (!ok) throw Error("identity failed"); }
const range=n=>Array.from({length:n},(_,i)=>i);
function mul(a,b) {
  let z=0;
  for(;b;b>>=1) {
    if (b&1) z^=a;
    a<<=1;
    if(a&4096) a^=0x1053;
  }
  return z;
}
function pow(a,n) {
  let z=1;
  for(;n;n>>=1,a=mul(a,a)) if(n&1) z=mul(z,a);
  return z;
}
const square=x=>mul(x,x);
const parity=x=>{x^=x>>8;x^=x>>4;return (0x6996>>(x&15))&1};
const lin=(columns,a)=>columns.reduce((v,c,i)=>v^(a>>i&1?c:0),0);
const first=f=>range(4096).find(f);
const h=first(x=>mul(square(x),x)===(x^1));
const u=first(x=>(square(x)^x)===1);
const v=first(x=>(square(x)^x)===u);
const cols=range(12).map(i=>mul(pow(h,i%3),mul(i%6>=3?u:1,i>=6?v:1)));
const unpack=x=>lin(cols,x), pack=[];
for(let i=0;i<4096;i++) pack[unpack(i)]=i;
check(new Set(pack).size===4096);
const product=(x,y)=>pack[mul(unpack(x),unpack(y))];
const sq=x=>product(x,x);

// A gate is XOR of a fixed output vector conditioned on one or two
// linear parities in disjoint input registers. Conjugate CX or CCX by
// reversible basis changes on each register. No helper is needed.
function tensor(n) {
  if(n===3) {
    const terms=[];
    for(let i=0;i<3;i++) {
      let c=0;
      for(let j=0;j<3;j++) {
        const d=product(1<<i,1<<j);
        c^=d;
        if(i<j) terms.push([(1<<i)|(1<<j),(1<<i)|(1<<j),d]);
      }
      terms.push([1<<i,1<<i,c]);
    }
    return terms;
  }
  check(n===6);
  // (a+bu)(c+du) = ac+bd + u((a+b)(c+d)+ac)
  return tensor(3).flatMap(([x,y,z])=>[
    [x,y,z^(z<<3)],[x<<3,y<<3,z],[x^(x<<3),y^(y<<3),z<<3]
  ]);
}
function circuit() {
  const ops=[];
  const add=(out,z,a,x,b=null,y=0)=>ops.push([out,z,a,x,b,y]);
  // norm(a+bw)=a²+ab+delta*b², w²+w=delta
  function norm(n,src,out,delta) {
    for(let i=0;i<n;i++) {
      const c=sq(1<<i);
      add(out,c,src,1<<i);
      add(out,product(delta,c),src,1<<(i+n));
    }
    for(const [x,y,z] of tensor(n)) add(out,z,src,x,src,y<<n);
  }
  function lift(n,src,inv,out) {
    for(const [x,y,z] of tensor(n)) {
      add(out,z,src,x^(x<<n),inv,y);
      add(out,z<<n,src,x<<n,inv,y);
    }
  }
  norm(6,0,1,8);
  norm(3,1,2,1);
  // GF(8) inverse extended by zero, with diagonal terms linearized.
  for(let i=0;i<3;i++) {
    const f=(i,j)=>product(sq(1<<i),sq(sq(1<<j)));
    add(3,f(i,i),2,1<<i);
    for(let j=0;j<i;j++) add(3,f(i,j)^f(j,i),2,1<<i,2,1<<j);
  }
  lift(3,1,3,4);
  lift(6,0,4,5);
  for(const [out,z,a,x,b,y] of ops) {
    check(out!==a && out!==b && (a!==b || !(x&y)));
    check(z && z<(1<<[12,6,3,3,6,12][out]));
  }
  return ops;
}
const ops=circuit(),back=ops.slice().reverse();
function run(q,gates) {
  for(const [out,z,a,x,b,y] of gates)
    if(parity(q[a]&x) && (b===null || parity(q[b]&y))) q[out]^=z;
}
// Root flag is the 12-input negative conjunction. Compute and
// uncompute with exact CCX (no measurements). 11 clean wires.
function ladder(q,d,reverse) {
  for(let j=0;j<11;j++) {
    const i=reverse?10-j:j;
    q[i]^=(i?q[i-1]:1^(d&1)) & (1^((d>>(i+1))&1));
  }
}
function point(d,b,n,m) {
  const q=[pack[b],0,0,0,0,0],flag=Array(11).fill(0);
  run(q,ops);
  ladder(flag,d,false);
  // 12 CCZ with a mask-dependent linear parity of N. A zero row
  // emits no phase. Each nonzero row uses a reversible pivot.
  let phase=0;
  for(let i=0;i<12;i++) phase^=flag[10] & (q[5]>>i) & parity(m&mul(n,cols[i]));
  ladder(flag,d,true);
  run(q,back);
  check(q[0]===pack[b] && !q.slice(1).some(Boolean) && !flag.some(Boolean));
  return phase;
}
function pmul(p,q) {
  const r=Array(p.length+q.length-1).fill(0);
  p.forEach((a,i)=>q.forEach((b,j)=>r[i+j]^=mul(a,b)));
  return r;
}
const at=(p,x)=>p.reduceRight((y,c)=>mul(y,x)^c,0);
const quad=i=>[2048^square(2*i)^(2*i),1,1];
const U=range(35).reduce((p,i)=>pmul(p,quad(i)),[1]);
const scale=range(4096).map(x=>mul(x,at(U,x)));
check(!scale.slice(1).includes(0));
// In-place triangular view. D[0],D[1] become D(x),D'(x), N[0] becomes N(x).
// Only public-constant multiplications. Reverse the shears in reverse order.
function view(D,N,x,undo) {
  function value() { D[0]^=mul(x,at(D.slice(1),x)); N[0]^=mul(x,at(N.slice(1),x)); }
  function deriv() { D[1]^=mul(square(x),at(D.filter((_,j)=>j>=3 && j%2),square(x))); }
  if(undo) { deriv(); value(); } else { value(); deriv(); }
}
function transposedMask(x,m) {
  const inv=pow(scale[x],4094);
  return range(12).reduce((r,i)=>r|(parity(m&mul(inv,1<<i))<<i),0);
}
function trial(t) {
  const roots=range(t).map(i=>pow(2,(97*i+19*t)%4095));
  check(new Set(roots).size===t);
  const errors=roots.map((x,i)=>pow(2,i*37+t));
  let pad=t%2?[1]:[0,1];
  for(let i=t;i<34-(t%2===0);i+=2) pad=pmul(pad,quad(i));
  const form=xs=>xs.reduce((p,x)=>pmul(p,[x,1]),pad);
  const D=form(roots).map(c=>mul(c,29)),N=Array(35).fill(0);
  roots.forEach((x,i)=>{
    const a=mul(29,mul(scale[x],errors[i]));
    form(roots.filter(y=>y!==x)).forEach((c,j)=>N[j]^=mul(a,c));
  });
  check(D.length===36);
  const saved=[...D,...N];
  let phase=0;
  for(let x=1;x<=4095;x++) {
    const m=(x*293+t*65)&4095;
    view(D,N,x,false);
    const p=point(D[0],D[1],N[0],transposedMask(x,m));
    const i=roots.indexOf(x);
    check((D[0]===0)===(i>=0));
    check(p===(i<0?0:parity(m&errors[i])));
    phase^=p;
    view(D,N,x,true);
    check(saved.every((v,j)=>v===(j<36?D[j]:N[j-36])));
  }
  return phase;
}
for(let b=0;b<4096;b++) {
  const q=[pack[b],0,0,0,0,0];
  run(q,ops);
  check(unpack(q[5])===pow(b,4094));
  run(q,back);
  check(q[0]===pack[b] && !q.slice(1).some(Boolean));
  const m=(153*b+17)&4095,n=(181*b+3)&4095;
  check(point(0,b,n,m)===parity(m&mul(n,pow(b,4094))));
  check(point(b,1,1,1)===Number(!b));
}
const phases=range(36).map(trial);
const forward=ops.filter(g=>g[4]!==null).length;
const pointT=2*forward+22+12, keyT=90647+106143;
const report={
  fieldBasis:cols, inverseChecks:4096, fullAlphabetPhasesByWeight:phases,
  positionsChecked:4095*phases.length, inverseForward:forward, pointT,
  extraClean:6+3+3+6+12+11, scanWidthAtMinimumEntry:71*12+41,
  estimatedStaticWithInheritedGauge:keyT+4026*pointT,
  splitFloorAt4026:keyT+4026*(21+11+12),
  official:null, status:"REJECTED_BEFORE_NATIVE_BUILD"
};
console.log(JSON.stringify(report,null,2));
