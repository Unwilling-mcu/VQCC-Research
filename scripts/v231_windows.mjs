// V231. Dependency-free Node module. No candidate is emitted.
function xor(a,b) {
  const c = new Set(a)
  for (const m of b) if (!c.delete(m)) c.add(m)
  return c
}
function mul(a,b) {
  const c = new Set()
  for (const x of a) for (const y of b) if (!c.delete(x|y)) c.add(x|y)
  return c
}
// All entry bits independent. Constant and linear terms are free.
// Every CCX or Fredkin introduces at most one product, including nested uses.
function lower(block) {
  const w=new Map(), one=new Set([0n])
  const read=i=>w.get(i)??new Set([1n<<BigInt(i)])
  for (const [gate,i,j,k] of block) {
    const a=read(i),b=j===undefined?null:read(j)
    if(gate==='X') w.set(i,xor(a,one))
    else if(gate==='CX') w.set(j,xor(b,a))
    else if(gate==='SWAP'){w.set(i,b);w.set(j,a)}
    else if(gate==='CCX') w.set(k,xor(read(k),mul(a,b)))
    else if(gate==='CSWAP'){
      const c=read(k),z=mul(a,xor(b,c))
      w.set(j,xor(b,z));w.set(k,xor(c,z))
    } else throw Error(gate)
  }
  const piv=new Map()
  for(const value of w.values()){
    let row=new Set([...value].filter(m=>m&(m-1n)))
    while(row.size){
      let p=0n
      for(const m of row) if(m>p) p=m
      if(!piv.has(p)){piv.set(p,row);break}
      row=xor(row,piv.get(p))
    }
  }
  const basis=[...piv.values()]
  function scalar(poly){
    const rows=new Map()
    let degree=0
    for(const m of poly){
      const ids=[]
      for(let i=0n;(m>>i)>0n;i++) if((m>>i)&1n) ids.push(i)
      degree=Math.max(degree,ids.length)
      if(ids.length===2) for(const i of ids) rows.set(i,(rows.get(i)??0n)^m^(1n<<i))
    }
    const linear=new Map()
    for(let x of rows.values()) while(x){
      const k=x&-x
      if(!linear.has(k)){linear.set(k,x);break}
      x^=linear.get(k)
    }
    return [degree,linear.size/2]
  }
  if(basis.length===2) basis.push(xor(...basis))
  return {rank:piv.size,forms:piv.size<3?basis.map(scalar):[]}
}
function scanner() {
  const arity={X:1,CX:2,SWAP:2,CCX:3,CSWAP:3}
  let block=[],charged=[],guard=null
  const result={operations:0,products:0,affineOnly:0,segments:0,pairs:0,triples:0,open:[]}
  function end(){
    if (block.length) result.segments++
    if (!charged.length) result.affineOnly+=block.length
    block=[];charged=[];guard=null
  }
  function feed(line){
    if(!line.trim()) return
    const [op,...args]=line.trim().split(/\s+/)
    result.operations++
    if(!Object.hasOwn(arity,op)){end();return}
    const q=args.splice(0,arity[op])
    if(q.length!==arity[op]||q.some(x=>!/^q\d+$/.test(x))||new Set(q).size!==q.length)
      throw Error(line)
    const when=args.join(' ')
    if(when&&!/^if b\d+$/.test(when)) throw Error(line)
    if(guard!==when) end()
    guard=when
    block.push([op,...q.map(x=>Number(x.slice(1)))])
    if(arity[op]!==3) return
    result.products++
    charged.push(block.length-1)
    if(charged.length>3){charged.shift();const drop=charged[0];block=block.slice(drop);charged=charged.map(i=>i-drop)}
    for(const n of [2,3]){
      if(charged.length<n) continue
      result[n===2?'pairs':'triples']++
      const {rank,forms}=lower(block.slice(charged.at(-n)))
      if(rank<n) result.open.push({end:result.operations,n,rank,forms})
    }
  }
  return {feed,finish(){end();return result}}
}

function report(source){
  const s=scanner()
  for(const l of source.trim().split(/\r?\n/)) s.feed(l)
  return s.finish()
}
function closed({n,forms,rank}){
  // Fix one control per product to obtain an affine restriction of
  // codimension <= number of products. Every quadratic output then
  // has polar rank at most twice that number.
  if(forms.some(([degree,half])=>degree===2 && half>=n)) return true
  // If exactly rank products suffice, the first non-affine product
  // must occur in the nonlinear output span and be decomposable.
  return rank===n-1 && !forms.some(([d,r])=>d===2 && r===1)
}
function check(){
  const g='CCX q0 q1 q2'
  if(report(g+'\n'+g).open[0].rank!==0) throw Error('cancellation')
  for (const op of ['HMR q2 b0','Z q1','POP_CONDITION','PUSH_CONDITION if b0'])
    if(report([g,op,g].join('\n')).pairs) throw Error('barrier')
  if(report(g+'\n'+g+' if b1').pairs) throw Error('guard')
  if(!closed(report(g+'\nCCX q3 q4 q2').open[0])) throw Error('polar')
  if(closed(report(g+'\nCCX q0 q4 q2').open[0])) throw Error('shared')
  if(lower([['CSWAP',0,1,2]]).rank!==1) throw Error('Fredkin')
}
check()

import {createReadStream} from 'node:fs'
import {createInterface} from 'node:readline'
const source=process.argv[2]??'research/public_frontier/v219_invsqrt/invsqrt.kmx'
const state=scanner()
for await (const line of createInterface({input:createReadStream(source),crlfDelay:Infinity})) state.feed(line)
const result=state.finish()
console.log(JSON.stringify({...result,unresolved:result.open.filter(x=>!closed(x))},null,2))
