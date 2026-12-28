"""Four disjoint 256-word groups from each eight-lane trace."""
from coding import load, transform, encode

for tag in ("random", "quantized"):
    src = load(tag)
    for planes in (0, 1):
        expected = []
        for block in range(4):
            group = src[256*block:256*(block+1)]
            expected.append(transform(group, "plane" if planes else "raw", False))
        for dbi in (0, 1):
            streams = []
            for block in range(4):
                group = src[256*block:256*(block+1)]
                words = transform(group, "gray_plane" if planes else "raw", False)
                streams.append(encode(words, "none", "gt4" if dbi else "off"))
            with open(f"{planes}{dbi}_{tag}.hex", "w") as f:
                for i in range(256):
                    x = flags = y = 0
                    for g in range(4):
                        for ui in range(8):
                            value = streams[g][8*i+ui]
                            flags |= (value >> 8) << (8*g+ui)
                            for bit in range(8):
                                address = (8*g+bit)*8 + ui
                                x |= ((value >> bit) & 1) << address
                                y |= ((expected[g][i][ui] >> bit) & 1) << address
                    print(f"{x:064x}{flags:08x}{y:064x}", file=f)

    # Baseline registers receive uncoded binary planes. The output pins now
    # have exactly the same activity as the two Gray-plane decoder runs.
    with open(f"00_{tag}_plane.hex", "w") as f:
        with open(f"10_{tag}.hex") as encoded:
            for line in encoded:
                y = line.strip()[-64:]
                print(f"{y}00000000{y}", file=f)
