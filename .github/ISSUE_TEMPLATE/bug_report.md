---
name: Bug report
about: Something is broken, math is wrong, or it crashes
title: ""
labels: bug
type: Bug
assignees: ""
---

**Expected Behavior:** What did you expect to happen?

**Actual Behavior:** What happened? If this was a numerical bug, include expected vs actual.

**Steps to reproduce**
If possible to include the code used to cause this problem, do so. Otherwise, describe the steps to reach it.

**Environment**

| System & ENV| Description / Answer|
| --- | --- |
| Backend | CPU / CUDA / HIP, or multiple.|
| Language | Python or C++.|
| OS + compiler | e.g. Ubuntu 25.10, gcc 14 |
| GPU + toolkit | if GPU backend, e.g. RX 6800, ROCm 10.2 / RTX 4060, CUDA 12.9 |
| CPU | if CPU backend.|
| Commit | output of `git rev-parse HEAD`, or the release name. |

**Severity**: LOW/MEDIUM/HIGH

**Severity Tag Reason:** Clarify your tag choice. Consider how this impacts the project, not just you, a bug that completely stopped you from using it but doesn't impact anyone else would technically be LOW. As the impact grows, and the chance of reaching it (like math being faulty in a commonly used layer) grows, the severity climbs. The severity just helps us see your perspective and triage the issue.

**Additional context**
Anything else helpful, like ctests that fail, error text, screenshots, or logs. If nothing can be provided, enter N/A.
