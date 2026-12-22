# Supplemental head-placement check

After the three planned fits began, the team requested one further fit to check whether the choice of shared Q and K heads matters. The motivation was the prior Phase 0.5 strict hybrid comparison, where fixed heads 1 and 2 solved more validation scenes than fixed heads 0 and 3. The signed model may behave differently.

Use heads 1 and 2 in **every** layer, numbered from zero. Everything else follows the [original protocol](PROTOCOL.md) for relu_hybrid. This keeps the same parameter count and changes which key columns are shared and initialized in four layers. Use the same validation metrics at 1,561 and 3,122 steps. Report this separately from the original three fits. No further head placements are planned.
