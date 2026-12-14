"""Bounded-workspace root scan for the full combo-m4 projective decoder.

The first six locator bits are folded into one retained conjunction. Four
intermediates are released before computing the suffix and rematerialized once.
"""
from pathlib import Path
import shutil
import tempfile


def cell(builder, locator, value, mask, work):
    from narrow_field130 import _selected_parity_ccz
    if tuple(map(len, (locator, value, mask, work))) != (12, 12, 12, 6):
        raise ValueError('Expected a 12-bit locator, value, mask and six helpers')
    builder.x(locator)
    def prefix(count, erase=False):
        steps = range(count-1, -1, -1) if erase else range(count)
        op = builder.del_and if erase else builder.init_and
        for i in steps:
            left = locator[0] if i == 0 else work[i-1]
            op(left, locator[i+1], work[i])
    prefix(5)
    prefix(4, erase=True)
    # work[4] holds the six-bit predicate. Other prefix slots are now clean.
    slots = [work[4],work[0],work[1],work[2],work[3],work[5]]
    for i in range(5):
        builder.init_and(slots[i],locator[6+i],slots[i+1])
    _selected_parity_ccz(builder,slots[5],locator[11],[value],mask)
    for i in reversed(range(5)):
        builder.del_and(slots[i],locator[6+i],slots[i+1])
    prefix(4)
    prefix(5, erase=True)
    builder.x(locator)


def masked_cell(builder, locator, value, mask, work):
    active=builder.alloc_bits(1)
    builder.bit_store(active,False)
    builder.bit_store(active[0],True,control=mask)
    builder.push_condition(active[0])
    cell(builder,locator,value,mask,work)
    builder.pop_condition()
    builder.bit_store(active,False)
    builder.free(active)


def build_candidate(tree, official, out, project):
    """Rebuild the complete source generator from the V218 public source kit."""
    from .v218_build import build
    out, tree, project = map(lambda p: Path(p).resolve(), (out,tree,project))
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix='pebble-source-') as tmp:
        stage = Path(tmp)/'decoder'
        shutil.copytree(tree,stage)
        # Preserve the archived upstream bindings. Apply our schedule in the
        # existing derived scan adapter after the original sources are checked.
        adapter, = stage.rglob('fusion_hook.py')
        text=adapter.read_text()
        marker='raw=inspect.getsource(adaptive.direct_finish_original_scan)'
        if text.count(marker)!=1:
            raise ValueError('Unexpected projective scan adapter')
        adapter.write_text(text.replace(marker, marker+"\n    assert raw.count('ladder = builder.alloc_qubits(10)') == 1\n    raw=raw.replace('ladder = builder.alloc_qubits(10)','ladder = builder.alloc_qubits(6)')"))
        driver=stage/'code/component.py'
        source=driver.read_text()
        marker='b = km.CircuitBuilder(); b.set_max_qubits(a.maxq)'
        if source.count(marker)!=1:
            raise ValueError('Unexpected complete generator binding')
        driver.write_text(source.replace(marker,'''from src.dqi.v221_pebble import masked_cell
V7.Adaptive.OriginalScan.point_cell=masked_cell
'''+marker))
        return build(stage,Path(official).resolve(),out,project,False)


def analytical_screen():
    # A prefix of s bits keeps s-1 intermediates, releases all but its head,
    # then expands the suffix through the first 11 bits for the final CCZ.
    return [dict(checkpoint_bits=s,peak_clean_helpers=max(s-1,12-s),
                 charged_per_nonzero_mask=11+s-2) for s in range(2,11)]


if __name__=='__main__':
    import sys
    print(build_candidate(*map(Path,sys.argv[1:])),flush=True)
