<!-- Be sure to read the project's rules and CONTRIBUTING.md before submitting.-->

Primary Changes:
-
Secondary Changes:
- (Or "- None")
Description:
<!-- Why this is needed, the approach taken, and any alternatives rejected, and what you did. Not every little thing needs explanation, but something large or risky in terms of math needs a note here.

- Feature Fixes, explain the feature and your implementation.
- Bug Fixes, explain what the bug was and how you resolved it, briefly.
- Mathematical Fixes, note the FP/INT D-Types impacted, and how off from baseline it was. Was this gradient only, or full?
- Performance Fixes, document briefly the improvements you see from this.
- Refactor Changes, explain why you refactored.
- Build/CI/Tool Changes, explain why it had to change and what your adjustment does.
- Docs/Tests, For tests explain why your adjusted test is better (or if you added, what it covers), or why this documentation clean up is needed.

-->

Relevant Issues/PR's (If applicable): None

## Type of Change (At least one must be checked.)
- [ ] Feature (New Layer, New Functionality, new OS/architecture support)
- [ ] Bug fix (A bug not related to math, like loading faults.)
- [ ] Mathematical Fix (A bug or improvement which impacts the math outputs of the project.)
- [ ] Performance (Speed)
- [ ] Refactor (no behavior change)
- [ ] Build / CI / tooling
- [ ] Docs / tests only

## Backend Impact (Untouched/Not applicable can be left blank or removed)
| Backend | Touched | Tested | GPU model / toolchain |
|---------|:-------:|:------:|-----------------------|
| CPU     | [ ]     | [ ]    |                       |
| CUDA    | [ ]     | [ ]    |                       |
| HIP     | [ ]     | [ ]    |                       |

Touched but not tested, and why:

## Correctness & Numerics (Not applicable can be left blank or removed)
<!-- N/A if no numerical code changed. -->
- Reference compared against (CPU baseline, NumPy, PyTorch, etc.):
- Tolerances used and rationale:
- [ ] Cross-backend results agree within tolerance
- [ ] Reduced-precision dtypes touched were checked (FP16/BF16/etc.)

## API / Compatibility (Not applicable can be left blank or removed)
- [ ] Contains Public API changes
- [ ] Contains a revision to the .bt file version.
- [ ] Behavior changes which could impact something a legacy user relied on, like odd math or specific mechanics.

Details of API/Compatibility changes:

## Reviewer Notes, If Any (Not applicable can be left blank.)
<!-- Risky or subtle parts of the diff, and where to focus. -->

## Checklist (For small, non-code commits, you may skip. Any code edits need a CPU test at worst.)
- [ ] CPU build + ctests pass (or explain why not applicable)
- [ ] GPU build + ctests pass on the GPU backends I touched. (or explain why not applicable)
- [ ] For non-trivial logic, I added tests. (Leave blank if not applicable)
- [ ] I covered Edge Cases. (zero-size tensors, non-contiguous strides, broadcasting, sizes not divisible by tile/warp width. Leave blank if not applicable)


## Optional Disclosure (Put NA if you refuse to answer. Any/ALL fields may be N/A)
- The Agent I used to research, adjust, or locate the fix: (N/A, None/Human, or AgentName)
- The hardware I was using for this was:
    - CPU: 
    - GPU: 
    - OS: 
- I have experimented with or built a model with BeanTensor before: [ ]
# Required Disclosure (All are required, if you cannot tick one, do not open the PR.)
- [ ] I did not, at any point, consult or use a model created by **Anthropic** (Like Claude).
- [ ] This commit is my own, and I am authorized to submit it.
- [ ] I agree this commit will fall under the projects MIT license if merged.
- [ ] AI generated or not, I did review the diff for problems before finalizing this PR.
- [ ] I have not made any false claims such as a lie about performing a test. 