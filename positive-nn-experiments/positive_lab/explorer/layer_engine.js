"use strict";

// The six-position, eight-layer B decoder from progression.py and network.py.
// The caller owns the packed input. Treat decoded weights as read-only.
function layerEngine(pack) {
  const V = 4096, D = 64, F = 128, H = 32, T = 6, L = 8;
  const f = Math.fround;
  const little = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;

  function unpack({seed, period, temperature, weights}) {
    if (!(temperature > 0 && Number.isFinite(temperature))) throw Error("Invalid temperature");
    let bytes;
    if (typeof Uint8Array.fromBase64 === "function") {
      bytes = Uint8Array.fromBase64(weights);
    } else {
      const raw = atob(weights);
      bytes = new Uint8Array(raw.length);
      for (let i = 0; i < raw.length; ++i) bytes[i] = raw.charCodeAt(i);
    }
    if (bytes.length !== 788480 * 4) throw Error("Unexpected B weight dimensions");
    const w = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
    if (!little) {
      const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
      for (let i = 0; i < w.length; ++i) w[i] = view.getFloat32(i * 4, true);
    }
    for (let i = 0; i < w.length; ++i) {
      if (!(w[i] >= 0 && Number.isFinite(w[i]))) throw Error("Invalid B weight");
    }
    let cursor = 0;
    function take(size) {
      const start = cursor;
      cursor += size;
      return w.subarray(start, cursor);
    }
    const embedding = take(V * D), read = take(D * V);
    const layers = Array.from({length:L}, () => ({
      q:take(D * D), k:take(D * D), v:take(D * D), o:take(D * D),
      up:take(D * F), down:take(F * D), bias:take(2 * 128)
    }));
    if (cursor !== w.length) throw Error("Incorrect B weight layout");
    return {seed, period, temperature, embedding, read, layers};
  }

  // Columnwise unit normalization belongs to the shared vocabulary readout.
  // Reuse its result across positions, layers and reruns on the same weights.
  function normalizedRead({read}) {
    const norms = new Float64Array(V);
    const result = new Float32Array(read.length);
    for (let i = 0; i < read.length; i += V) {
      for (let j = 0; j < V; ++j) norms[j] += f(read[i+j] * read[i+j]);
    }
    for (let j = 0; j < V; ++j) norms[j] = f(Math.sqrt(f(f(norms[j]) + 1e-6)));
    for (let i = 0; i < read.length; i += V) {
      for (let j = 0; j < V; ++j) result[i+j] = read[i+j] / norms[j];
    }
    return result;
  }

  const models = pack.models.map(unpack);
  const heads = models.map(normalizedRead);
  const rows = n => Array.from({length:T}, () => new Float32Array(n));
  // Only scratch arrays are shared between calls. Everything in a returned trace
  // remains stable when another prompt or intervention is processed.
  const input = rows(D), q = rows(D), k = rows(D), v = rows(D);
  const mixed = rows(D), u = rows(D);

  function norm(row, start, n, rms) {
    let sum = 0;
    for (let j = start; j < start+n; ++j) sum += f(row[j] * row[j]);
    return f(Math.sqrt(f(f(rms ? sum / n : sum) + 1e-6)));
  }
  function normalize(row, start, n, rms) {
    const d = norm(row,start,n,rms);
    for (let j = start; j < start+n; ++j) row[j] /= d;
  }

  // Six rows share each matrix element. The Float32Array stores round each
  // multiply-add to match the precision used by the saved Torch model.
  function linear(x, w, y) {
    const x0=x[0], x1=x[1], x2=x[2], x3=x[3], x4=x[4], x5=x[5];
    const y0=y[0], y1=y[1], y2=y[2], y3=y[3], y4=y[4], y5=y[5];
    const width = y0.length;
    y0.fill(0); y1.fill(0); y2.fill(0); y3.fill(0); y4.fill(0); y5.fill(0);
    let offset = 0;
    for (let i = 0; i < x0.length; ++i) {
      const a=x0[i], b=x1[i], c=x2[i], d=x3[i], e=x4[i], g=x5[i];
      for (let j = 0; j < width; ++j) {
        const weight = w[offset++];
        y0[j] += a*weight; y1[j] += b*weight; y2[j] += c*weight;
        y3[j] += d*weight; y4[j] += e*weight; y5[j] += g*weight;
      }
    }
  }

  function readout(index, row) {
    const weights = heads[index], logits = new Float32Array(V);
    const scale = f(18 * models[index].temperature), length = norm(row,0,D,false);
    for (let i = 0; i < D; ++i) {
      const a = f(scale * f(row[i] / length)), offset = i * V;
      for (let j = 0; j < V; ++j) logits[j] += a * weights[offset+j];
    }
    return logits;
  }

  function attend(x, layer) {
    linear(x,layer.q,q);
    linear(x,layer.k,k);
    linear(x,layer.v,v);
    const attention = [rows(T),rows(T)];
    for (let h = 0; h < 2; ++h) {
      const start = H*h, end = start + H;
      for (let i = 0; i < T; ++i) {
        normalize(q[i],start,H,false);
        normalize(k[i],start,H,false);
      }
      for (let i = 0; i < T; ++i) {
        // Strictly previous positions. Only BOS can read itself.
        const stop = i === 0 ? 1 : i, a = attention[h][i];
        let sum = 0;
        for (let j = 0; j < stop; ++j) {
          let dot = 0;
          for (let r = start; r < end; ++r) dot = f(dot + q[i][r] * k[j][r]);
          const score = f(f(12 * dot) + 4 * layer.bias[128*h + i-j]);
          a[j] = Math.exp(score);
          sum += a[j];
        }
        sum = f(sum);
        for (let j = 0; j < stop; ++j) a[j] /= sum;
        for (let r = start; r < end; ++r) {
          let value = 0;
          for (let j = 0; j < stop; ++j) value = f(value + a[j] * v[j][r]);
          mixed[i][r] = value;
        }
      }
    }
    return attention;
  }

  function residual(base, update, scale) {
    for (let i = 0; i < T; ++i) {
      const row = update[i];
      normalize(row,0,D,true);
      for (let j = 0; j < D; ++j) row[j] = base[i][j] + f(scale * row[j]);
      normalize(row,0,D,true);
    }
  }

  function compete(z, h) {
    for (let i = 0; i < T; ++i) {
      for (let start = 0; start < F; start += 8) {
        let total = 0;
        for (let j = start; j < start+8; ++j) {
          h[i][j] = z[i][j] * z[i][j];
          total += h[i][j];
        }
        const d = f(0.5 + f(total));
        for (let j = start; j < start+8; ++j) h[i][j] /= d;
      }
    }
  }

  function valid(index, size) {
    return Number.isInteger(index) && index >= 0 && index < size;
  }

  // Zero-based layer, position and unit. h includes the edit. finalOnly leaves
  // the seven earlier logits null and keeps all states, activations and attention.
  function predict(modelIndex, ids, edit = null, finalOnly = false) {
    if (!valid(modelIndex,models.length)) throw RangeError("Unknown model");
    if (ids.length !== T) throw RangeError("Expected six token IDs");
    if (edit !== null && !(valid(edit.layer,L) && valid(edit.position,T) && valid(edit.unit,F)
          && Number.isFinite(edit.scale) && edit.scale >= 0)) throw RangeError("Invalid unit edit");
    const model = models[modelIndex], layers = [];
    for (let i = 0; i < T; ++i) {
      if (!valid(ids[i],V)) throw RangeError("Unknown token ID");
      const offset = ids[i] * D;
      input[i].set(model.embedding.subarray(offset,offset+D));
      normalize(input[i],0,D,true);
    }
    let x = input;
    for (let depth = 0; depth < L; ++depth) {
      const layer = model.layers[depth];
      const attention = attend(x,layer);
      linear(mixed,layer.o,u);
      residual(x,u,1);
      const z = rows(F), h = rows(F), state = rows(D);
      linear(u,layer.up,z);
      compete(z,h);
      if (edit !== null && edit.layer === depth) h[edit.position][edit.unit] *= edit.scale;
      linear(h,layer.down,state);
      residual(u,state,f(.35));
      const logits = finalOnly && depth !== L-1 ? null : readout(modelIndex,state[T-1]);
      layers.push({h,attention,state,logits,z});
      x = state;
    }
    return {logits:layers[L-1].logits, layers};
  }

  return {models,predict};
}
