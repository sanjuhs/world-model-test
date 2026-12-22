# Legacy job cleanup

The three legacy continuation jobs were retired on 22 December 2026. Before termination, all three commands and stopped process states matched the local pause record. Every saved stage-six checkpoint matched its recorded 30M validation hash. The phase2_watch and patch_refresh monitors were also terminated. All five processes and their five waiting parent commands were verified to have exited. No new seeds were queued.

The three on-disk checkpoints at 30,002,150 targets, the partial progress logs, and the completed width comparison are intact. Unsaved in-memory work beyond 30M was discarded. No job can now be resumed with a process signal. The [earlier status](../phase05/LEGACY_STATUS.md) describes the historical pause before this cleanup.
