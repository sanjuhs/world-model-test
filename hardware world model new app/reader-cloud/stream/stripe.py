"""Interleave three independent logical frames across physical frames."""
from vectors import inputs, replay, reserved


def rotate(rows, n):
    return rows[n:]+rows[:n]


def save(name, modes):
    words = [rotate(inputs(m),136*i) for i,m in enumerate(modes)]
    stream = [x for group in zip(*words,strict=True) for x in group]
    assert len(stream) == 12*136
    with open(name+".rom","w") as f:
        for x in stream:
            print(f"{x:032x}",file=f)
    escapes = sum(map(reserved,stream))
    with open(name+".act","w") as act, open(name+".expected","w") as out:
        for i, mode in enumerate(modes):
            rows, _, _ = replay(mode, True)
            vectors = [r for r in rows if r[10]]
            results = [r for r in rows if r[12]]
            for row in rotate(vectors,128*i):
                if row[10]:
                    print(f"{row[8]:08x}",file=act)
            for row in rotate(results,64*i):
                if row[12]:
                    print(f"{row[15]:01x}{row[14]:02x}{row[13]:08x}",file=out)
    print(name, "escapes", escapes, "wire beats", 1644+escapes)


if __name__ == "__main__":
    save("mixed",("random","quantized","edge"))
    save("random",("random",)*3)
    save("quantized",("quantized",)*3)
