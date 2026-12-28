"""Common timing over both fixed-TX patterns. Offset rows reuse a waveform."""
from fast import D,read,only,save

def table():
    tt=read(D.parent/'channel.csv',corner='tt')
    assert len(tt)==2
    for sample in (475,385):
        for capture in range(400,239,-20):
            rows=[only(D/f'{mode}_{sample}.csv',capture_ps=capture) for mode in ('random','quantized')]
            first=min(float(r['first_ps']) for r in rows)
            last=max(float(r['last_ps']) for r in rows)
            margin=min(float(r['margin_mV']) for r in rows)
            slew=max(float(r['slew_max_ps']) for r in rows)
            earliest=min(float(r['early_slack_ps']) for r in rows)
            latest=min(float(r['late_slack_ps']) for r in rows)
            nominal=int(all(int(r['nominal_ok']) for r in rows))
            wide=int(all(int(r['wide_ok']) for r in rows))
            # Translate the earlier TT time reference only for the unchanged
            # TT sample strobe. The analog contiguous guard must cover the shift.
            shift=400-capture
            joint=None
            if sample==475:
                joint=int(nominal and all(
                    int(r['wide_ok']) and float(r['slew_max_ps'])<=50
                    and float(r['setup_ps'])>=shift and float(r['last_ps'])+shift<=430
                    and float(r['first_ps'])+shift>=270 for r in tt))
            yield dict(sample_ps=sample,capture_ps=capture,advance_ps=shift,
                       random_fJ=float(rows[0]['total_fJ']),quantized_fJ=float(rows[1]['total_fJ']),
                       first_ps=first,last_ps=last,early_slack_ps=earliest,wide_late_slack_ps=latest,
                       min_margin_mV=margin,max_slew_ps=slew,
                       errors=sum(int(r['errors']) for r in rows),nominal_ok=nominal,wide_ok=wide,
                       also_tt_nominal=joint)

def joint():
    # Treat capture as an observation reference, bounding shifts to the tested
    # interval and the contiguous analog setup reserve of the existing waveforms.
    rows=read(D.parent/'channel.csv',corner='tt')+[
        only(D/f'{m}_475.csv',capture_ps=400) for m in ('random','quantized')]
    assert all(r['pass_screen']=='1' and r['transition_errors']=='0' for r in rows)
    first=min(float(r['first_ps']) for r in rows)
    last=max(float(r['last_ps']) for r in rows)
    earliest=max(0.,270-first)
    for tag,late,limit in [('nominal',430,50),('wide',500,100)]:
        assert all(5<=float(r['slew_min_ps'])<=float(r['slew_max_ps'])<=limit for r in rows)
        latest=min(160.,late-last,min(float(r['setup_ps']) for r in rows))
        shift=round((earliest+latest)/2)
        yield dict(screen=tag,sample_ps=475,capture_min_ps=400-latest,capture_max_ps=400-earliest,
                   center_ps=400-shift,earliest_arrival_ps=first+shift,latest_arrival_ps=last+shift,
                   early_reserve_ps=first+shift-270,late_reserve_ps=late-last-shift)

if __name__=='__main__':
    save(D/'screen.csv',list(table()))
    save(D/'joint.csv',list(joint()))
