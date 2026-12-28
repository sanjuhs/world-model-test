# How stable are the four 500 MHz phases?

[System study](../README.md) · [Delay-line simulation](taps.py) · [100 results](results.csv) · [Analog array](../analog/README.md) · [Digital timing](../digital/README.md)

**Both process corners can be tuned to less than 3 ps of spacing error in this simulation. Holding that tuning fixed fails the 20 ps screen for every tested supply change, even ±1%.** A fixed delay line therefore does not establish that the selected sampling points are available in hardware. The system budget reserves power for active phase control.

## What ngspice simulated

A 500 MHz clock has a 2,000 ps period. Four equally spaced rising edges give one selection every 500 ps, or 2 Gb/s per data lane. [The circuit](taps.py) uses 16 CMOS inverters with a shared ideal trim capacitance on each stage. Stages 4, 8, 12 and 16 each drive two isolating inverters and a 12 fF load. A dummy gate balances the final tap. An ideal 20 ps input edge excites the chain. The sweep uses the [same pinned ICsprout55 SVT models](../../reader-prototype/analog/analog.py) as the other circuits.

The coarse search steps from 1 to 43 fF in 2 fF increments. A 0.1 fF search extends 1.2 fF around the best coarse value. Each corner gets a separate optimum. These are ideal capacitor settings, with no model of switch parasitics, tuning resolution, matching or calibration accuracy.

The script finds the 50% rising crossings in the 9–11 ns window. Each tap must rise exactly once. It evaluates the three intervals in tap order and the wraparound interval back to tap 1, modulo 2,000 ps. The largest absolute departure from 500 ps must be at most 20 ps. Supply power is the signed integral of −V × I over 7–15 ns divided by 8 ns. It includes the line and tap buffers, with the input waveform supplied externally.

| Corner | Trim per stage | Four intervals (ps) | Worst error | Chain power |
|---|---:|---|---:|---:|
| Typical, 1.20 V, 27 °C | 42.7 fF | 499.71, 499.74, 500.91, 499.64 | 0.91 ps | 0.599 mW |
| Slow, 1.08 V, 125 °C | 20.8 fF | 498.44, 498.44, 500.50, 502.62 | 2.62 ps | 0.276 mW |

At nominal supply the 20 ps screen passes 13 typical settings from 42.1 to 43.3 fF and six slow settings from 20.6 to 21.1 fF. The ranges do not overlap. The lower power at the slow corner reflects a different trim, temperature, supply and process.

| Fixed nominal trim | −2% supply | −1% supply | +1% supply | +2% supply |
|---|---:|---:|---:|---:|
| Typical worst spacing error (ps) | 55.64 | 27.39 | 25.44 | 50.17 |
| Slow worst spacing error (ps) | 75.20 | 35.25 | 38.54 | 72.67 |

These are relative spacings over one cycle. The experiment does not measure absolute phase from a recovered strobe, falling-edge duty, phase noise, lock time, tap glitches, or lane mismatch. The [analog handoff](../analog/handoff.csv) independently sets sample and capture timing. Its selected typical 475/400 ps and slow 665/540 ps offsets still require a practical tracking loop and pulse generation. A passing interval check gives no guarantee of 20 ps jitter or of the resulting data eye.

## Clock power in the system budget

One TX and one RX endpoint share each group of 32 data lanes. The three [system](../system.py) allowances for delay-locked loops and phase control are **all-in per endpoint**, including the delay line. The calculated 0.599 mW typical line already consumes nearly the whole lowest allowance. The middle and upper values test the cost of control and tuning. No closed loop, phase detector or interpolator was built here.

One differential forwarding path is additional per group. The [earlier clock run](../../reader-recheck/clock/results.csv) gives 0.5847557 mW at 500 MHz, typical process, 0.30 V wire swing, 0.8 pF and 32 loads of 4 fF. Its original DDR row has rate 1 because that study used two bits per clock. This study uses four. The clock rate is the same. The [analog array](../analog/README.md) already includes its local distribution trees.

| Phase allowance per endpoint | Two endpoints plus forwarded pair per group | 512 lanes, 16 groups |
|---:|---:|---:|
| 0.6 mW | 1.785 mW | 28.56 mW |
| 2 mW | 4.585 mW | 73.36 mW |
| 6 mW | 12.585 mW | 201.36 mW |

The table holds the short, light clock route fixed. The corresponding 3.2 pF forwarding row draws 0.8224 mW per group. Substituting it would add 3.80 mW across 16 groups. Both are standalone forwarding estimates with equivalent loads. Neither connects the forwarding circuit, delay line and full analog array in one transient.

## Reproduce

Use Python 3, NumPy 2, ngspice and curl. The [model loader](../../reader-prototype/analog/analog.py) verifies the four model files by SHA-256 and keeps them in an external cache. From this directory run the following command to regenerate the result table.

```sh
python3 taps.py --workers 4
```
