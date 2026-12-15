// V223 adaptive dyadic quadratic phase oracle, independent of V221 digit recurrence.
// Numeric screen uses the inherited relative 2^-24 envelope on 1..3133452.
// Direct bit monomials have exact integer phase ticks at resolution 2^-45.
"use strict";
const max=3133452, unit=2**45, tau=2**24;
const f=x=>1/Math.sqrt(x);
const tick=x=>Math.round(unit*x);
function coefficients(a,k) {
  const n=2**k-1, h=Math.floor(n/2);
  const c=f(a);
  const A=n?(f(a+n)-c)/n:0;
  const B=h?(A-(f(a+h)-c)/h)/(n-h):0;
  const terms=[[0,tick(c)]];
  for(let i=0;i<k;i++) {
    const x=2**i;
    terms.push([x,tick((A-B*n)*x+B*x*x)]);
    for(let j=0;j<i;j++) terms.push([x+(1<<j),tick(2*B*x*2**j)]);
  }
  return terms.filter(([,y])=>y%unit);
}
const stats={leaves:0,byFreeBits:{},inputs:0,peakRatio:0,worst:0,
  gatedLinear:0,gatedQuadratic:0,nonCliffordTerms:0};
function emit(a,k) {
  if(a>max) return;
  const n=2**k;
  if(a>0 && a+n-1<=max) {
    const terms=coefficients(a,k);
    let peak=-1,worst=0;
    for(let j=0;j<n;j++) {
      let ticks=a===1&&k===0?unit:0;
      for(const [m,c] of terms) if((j&m)===m) ticks+=c;
      if(a+j===1 && ticks===0) ticks=unit;
      const ratio=Math.abs(ticks/unit*Math.sqrt(a+j)-1)*tau;
      if(ratio>peak){peak=ratio;worst=a+j;}
      if(peak>0.99) break;
    }
    if(peak<=0.99) {
      stats.leaves++; stats.inputs+=n;
      stats.byFreeBits[k]=(stats.byFreeBits[k]||0)+1;
      if(peak>stats.peakRatio){stats.peakRatio=peak;stats.worst=worst;}
      for(const [m,c] of terms) {
        if(c%(unit/4)) stats.nonCliffordTerms++;
        if(!m) continue;
        // Per leaf cache prefix AND bit i. For each pair add one further
        // temporary AND with bit j, rotate, then phase-correctly erase.
        if(m&(m-1)) stats.gatedQuadratic++;
        else stats.gatedLinear++;
      }
      return;
    }
  }
  if(!k) { if(a) throw Error("bad singleton"); return; }
  emit(a,k-1); emit(a+n/2,k-1);
}
emit(0,22);
if(stats.inputs!==max) throw Error("domain");
stats.optimisticCharged=stats.gatedLinear+stats.gatedQuadratic;
stats.widthTimesTLowerScreen=22*stats.optimisticCharged;
stats.official=null;
console.log(JSON.stringify(stats,null,2));
