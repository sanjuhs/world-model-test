"""Aggregate the retained per-matrix statistics without network access."""
import csv,math
from sample import HERE,BINS,TOTAL_FIELDS,save

FIELDS=('rows','weights','groups','admitted','rejected','local_only','local_failed',
        'changed_groups','sum_sq','quant_err_sq','bounded_err_sq')


def load():
    with (HERE/'projections.csv').open() as f:
        for row in csv.DictReader(f):
            yield {k:(v if k=='projection' else float(v) if k.endswith('_sq') else int(v))
                   for k,v in row.items()}


def summarize(rows):
    for p in ('q','k','v','o','gate','up','down','head','all'):
        part=[r for r in rows if p=='all' or r['projection']==p]
        stats={f:sum(r[f] for r in part) for f in TOTAL_FIELDS}
        def weighted(limit):
            return sum(r['input_dim']*r['output_dim']*
                       (sum(r[f'span{k}'] for k in range(limit+1))/r['rows'])
                       for r in part)
        norm=stats['sum_sq']
        size=sum(r['input_dim']*r['output_dim'] for r in part)
        yield dict(projection=p,matrices=len(part),matrix_weights=size,
                   **{f:stats[f] for f in FIELDS},
                   max_span=max(k for k in BINS if stats[f'span{k}']),
                   rows_pct_eligible=100*stats['admitted']/stats['rows'],
                   expanded_pct_MAC_eligible=100*weighted(5)/size,
                   weight_rel_L2=math.sqrt(stats['quant_err_sq']/norm),
                   bounded_rel_L2=math.sqrt(stats['bounded_err_sq']/norm))


def thresholds(rows):
    size=sum(r['input_dim']*r['output_dim'] for r in rows)
    n=sum(r['rows'] for r in rows)
    for k in range(0,10):
        hits=[sum(r[f'span{i}'] for i in range(k+1)) for r in rows]
        mass=sum(r['input_dim']*r['output_dim']*h/r['rows'] for h,r in zip(hits,rows))
        yield dict(span_limit=k,local_bits=1+(8*65536*2047*(1<<k)).bit_length(),
                   ring_bits=1+(192*65536*2047*(1<<k)).bit_length(),
                   sampled_rows=n,eligible_rows=sum(hits),fallback_rows=n-sum(hits),
                   expanded_pct_MAC_eligible=100*mass/size)


if __name__=='__main__':
    data=list(load())
    save('summary.csv',list(summarize(data)))
    save('thresholds.csv',list(thresholds(data)))
