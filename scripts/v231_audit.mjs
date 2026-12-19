function audit(read){
  const base=read('222-verified'),v=read('219-verified-portfolio'),b=read('225-baseline'),c=read('228-control')
  const check=(t)=>{if(!t)throw Error('inconsistent receipt')}
  const same=(x,y)=>Math.abs(x/y-1)<1e-12
  const m=base.archive.members
  for(const files of [m,b.archive.members,c.baseline_members]){
    check(Object.keys(files).length===18)
    for(const [name,h] of Object.entries(m)) check(files[name]===h && /^[a-f0-9]{64}$/.test(h))
  }
  check(b.archive.sha256===base.archive.sha256)
  const reference={invsqrt:2076774.233715282,dqi:24439463583672.93,dfthcsos:3355599588.3155375}
  const tasks={}
  let log=0
  for(const t of Object.keys(reference)){
    const chem=t==='dfthcsos',inv=t==='invsqrt'
    tasks[t]={}
    for(const panel of ['default','holdout']){
      const a=chem?c.control[panel]:v[panel==='default'?'default':'paired'][t].selected
      const Q=a.num_qubits,T=inv?a.toffoli_equivalent:a.toffoli_count
      const factor=chem?a.lambda_eff:inv?1:a.repetition_factor
      check(a.status==='PASS' && a.verified_shots===(chem?78016:inv?200540928:102400))
      check(same(a.score,Q*T*factor*(chem||inv?1:Q)))
      if(chem){
        check(a.submission_sha256===base.checks[2].submission_sha256)
        check(a.metrics.error_1<=.02 && a.metrics.error_2<=.02)
      }else check(m[t+'.kmb']===a.circuit_sha256)
      if(inv)check(a.worst_error_over_tolerance<=1)
      if(panel==='default'){
        check(a.score===base.costs[t])
        log+=Math.log(reference[t]/a.score)
      }
      tasks[t][panel]={Q,T,factor,cost:a.score,shots:a.verified_shots,
        ...(chem?{metrics:a.metrics}:inv?{worst_ratio:a.worst_error_over_tolerance}:{value_errors:a.value_errors,phase_errors:a.phase_errors})}
    }
  }
  check(same(Math.exp(log/3),base.local))
  return {archive:base.archive,tasks,recomputed_gm:Math.exp(log/3)}
}
import {readFileSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import assert from 'node:assert/strict'
const read = n=>JSON.parse(readFileSync('receipts/v'+n+'.json','utf8'))
const observed=audit(read)
const {baseline,sprint}=read('231-frontier')
assert.deepEqual(observed.archive,baseline.archive)
assert.deepEqual(observed.tasks,baseline.tasks)
assert.ok(Math.abs(observed.recomputed_gm-baseline.recomputed_gm)<1e-10)
assert.equal(execFileSync('git',['hash-object',sprint.invsqrt.input],{encoding:'utf8'}).trim(),sprint.invsqrt.git_blob)
const scan=JSON.parse(execFileSync(process.execPath,['scripts/v231_windows.mjs'],{encoding:'utf8'}))
for(const [key,value] of Object.entries(scan)) assert.deepEqual(sprint.invsqrt[key],value)
console.log('Receipt consistency and KMX window audit passed. No native verification.')
