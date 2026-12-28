"""Isolate zero-delay feedback races with controlled one-picosecond perturbations."""
from pathlib import Path
import os,re,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from deltas import clock
from count import traces,saved

HERE=Path(__file__).resolve().parent
LEAF='_11379_leaf2'


def run(mapped,routed,netlist,out):
    source=(HERE.parents[1]/'reduction/packer/tb.sv').read_text()
    orig=(routed/'functional.v').read_text()
    ref=clock(mapped/'random.vcd')
    assert len(ref)==293 and len(ref['root'])==40 and len(ref[LEAF])==4
    options=[('mapped',400,0,0),('routed',400,0,0),('shift',1400,0,0),
             ('flop',400,1,0),('enable',400,0,1),('both',1400,1,0)]
    def one(option):
        name,stim,tcq,ena=option
        if name in ('mapped','routed'):
            path={'mapped':mapped,'routed':routed}[name]
            logs=(path/'random.test.log').read_text()
        else:
            path=out/name
            path.mkdir()
            s=orig.replace('`timescale 1ns/10ps','`timescale 1ns/1ps')
            if tcq:
                # Preserve the supplied UDP truth tables. Delay the
                # output buffer of positive-edge negative-Q cells.
                def delay(m):
                    v,n=re.subn(r'buf \(QN, int_fwire_IQN\);',
                                'buf #0.001 (QN, int_fwire_IQN);',m[0])
                    assert n==1
                    return v
                s,n=re.subn(r'module DFFHQNx[123]_ASAP7_75t_R .*?endmodule',delay,s,flags=re.S)
                assert n==3
            if ena:
                assert 'assign delayed_ENA = ENA;' in s
                s=s.replace('assign delayed_ENA = ENA;','assign #0.001 delayed_ENA = ENA;')
            (path/'functional.v').write_text(s)
            assert source.count('#400;')==1
            (path/'bench.sv').write_text(source.replace('#400;',f'#{stim};'))
            subprocess.run(['iverilog','-g2012','-s','tb','-o','sim','bench.sv',
                            netlist,'functional.v'],cwd=path,check=True)
            result=subprocess.run(['vvp','./sim','+mode=random','+dump'],cwd=path,
                                  text=True,capture_output=True)
            logs=result.stdout
            (path/'random.test.log').write_text(logs)
            assert result.returncode==0,logs[-200:]
        assert 'PASS,random,784,288,9365' in logs
        obs=clock(path/'random.vcd')
        missed={k for k in ref if obs[k]!=ref[k]}
        assert not (set(obs)-set(ref))
        if name=='mapped':
            raw=34560
        else:
            raw=next(traces('packer',netlist,path))['gated_ff_rises']
        return dict(mode=name,setup_to_posedge_ps=3000-stim,ff_output_ps=tcq,
                    icg_enable_ps=ena,output_words=288,output_flips=9365,
                    memory_root_rises=len(obs['root']),leaf_rises=len(obs[LEAF]),
                    mismatched_gate_sequences=len(missed),vcd_gated_ff_rises=raw)
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(one,options))
    saved(out/'variations.csv',rows)
    print((out/'variations.csv').read_text())


if __name__=='__main__':
    run(*(Path(x).resolve() for x in sys.argv[1:]))
