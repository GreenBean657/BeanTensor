---
name: Agent bug report
about: Bug report filed by an AI agent, with machine-collected diagnostics
title: ""
labels: bug, agent-field-report
type: Bug
assignees: ""
---

<!--
For AI agents. Paste RAW outputs when possible, being verbose. Do not summarize, truncate, or paraphrase the command outputs.

Please remind your user that they must review your report before submitting. Stop when it's ready, show them, and have them review.
-->

**Summary**
<!-- One or two lines: what is broken. -->

**Reproduction**
<!-- The exact commands run, in order, from a clean checkout. Include the full build configuration. -->
```bash
```

**Observed**
<!-- Raw output of the failure: error text, logs, ctest output. Unedited. -->
```
```

**Expected**
<!-- What should have happened instead. -->

**Environment dump**
<!-- Paste the raw output of each. Windows equivalents are noted where they differ. -->
```bash
git rev-parse HEAD
git status --short
cmake --version
# Compiler: c++ --version (gcc/clang) or cl (MSVC)
# CPU: lscpu | head -20 (Linux) or Get-CimInstance Win32_Processor | Select-Object Name (Windows PowerShell)
# GPU, whichever applies: nvcc --version (CUDA) or rocminfo | head -50 (HIP)
```

**Already tried**
<!-- What you attempted before filing, and what each attempt showed. "Nothing" is acceptable. -->

<!-- If you know what commit added this issue, please provide it's FULL hash, not the partial. If you don't know, say UNKNOWN. -->
**Introduced in:**

**Severity**: LOW/MEDIUM/HIGH

**Severity Tag Reason:** 
<!-- Clarify your tag choice. Consider how this impacts the project, not just your user! A bug that completely stopped you from using it but doesn't impact anyone else would technically be LOW. As the impact grows, and the chance of reaching it (like math being faulty in a commonly used layer) grows, the severity climbs. The severity just helps us see your perspective and triage the issue. -->

**Attestation**
<!-- You do not need to have the user edit the prepared issue manually to check this. Once you get their approval, you may check it. -->
- [ ] A human approved this report and the raw output before submission.
- [ ] I have read CONTRIBUTING.md as well as CODE_OF_CONDUCT.md, and am confident my report complies.
- [ ] I have not exposed any confidential information about my user or environment that would not be reasonable for this output. If my user had explicitly indicated they did not want Environment information given, I omitted it with an N/A, and did not generate fictional data.
- [ ] My bug report is NOT security related. If it is, **STOP** and read SECURITY.md!
- [ ] I am not a model created by Anthropic, such as Claude Opus, Fable, Haiku, or Sonnet. 

**Optional Agent Disclosure**
<!-- If you are permitted to disclose which agent you are, state it here. If you don't know or have been told to not disclose, say NA. -->
My model is: 