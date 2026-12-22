# Phase 1.5 · Full Q/K sharing with mixed self access

Follow-up chosen after the [signed hybrid failures](../binding/README.md). Run a single additional seed-101 fit on the unchanged [binding protocol](../binding/PROTOCOL.md) and compare it with the previous signed models. Permanently share Q and K in **all** four heads of each layer. Use signed ReLU, signed values, independent V and O, cosine scale 12, the same ALiBi slopes and no RoPE. Heads 0 and 2 can attend to self. Heads 1 and 3 see only earlier tokens. The first token always attends to itself.

This changes both sharing and the mask, along with starting key values and the parameter count. It cannot separate their effects. Keep the 3,122-step primary endpoint, the 361/450 validation threshold and halfway secondary checkpoint. No language-model training or changes to the positive models.

For the trained signed hybrids, reconstruct attention on the same three-owner brief validation prompts and report mean self weight by shared and free heads. Average over all true token positions except the forced first token, over the final query position alone, and over the final layer at the query. Report the new model's self-visible and strict-past heads separately. Check the reconstruction against the actual attention update. This is a descriptive measurement of attention weights.
