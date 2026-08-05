# Release contents

This package is a GitHub-ready lightweight source release.

Included:

- CL-PINN source and tests;
- the pinned read-only DeepXDE source snapshot;
- a sub-megabyte frozen first-version code snapshot used by regression tests;
- controlled external-baseline implementations;
- environment metadata and validation helpers;
- compact aggregate result tables;
- public data and reproducibility documentation.

Excluded:

- `.git` and local editor/agent settings;
- raw experiment directories, checkpoints, logs, and large arrays;
- complete Burgers, Allen--Cahn, and Poisson reference datasets;
- official baseline repository snapshots and their nested Git histories;
- paper drafts, reviewer correspondence, submission files, and author working
  notes;
- experiment archives, migration packages, backups, and caches.

The original 79 GB working directory was not modified or pruned while creating
this release.
