# Contributing to BeanTensor

Thank you so much for wanting to contribute to this project! I want to keep it growing forever, and your help is much appreciated.


## Commit Rules
- When possible, follow the provided templates for PR's and issues. If you ABSOLUTELY need to diverge, please make it clear why.

- For, AI, the rules are simple:
  - The usage of most LLM's is **allowed for all purposes**, including building your issue/PR, testing it, and even pushing it via MCP/gh.
  - You may **NOT use a model built by Anthropic. This includes but is not limited to Claude in all forms, including Fable, Opus, Haiku, and Sonnet** for the purposes of working on this repository.
    - These models have been confirmed to contain aggressive safeguarding and bias, as well as have been known for subtle sabotage of ML projects. This rule is to protect this repository from a tainted commit.
  - You must still review the LLM's work. If it's touching areas you don't understand, or the diff is too massive, ask questions to your LLM or get tests added - don't suggest without good confidence.

- Any commit touching sensitive areas should be adding tests.

## Project conventions
- CUDA and HIP backends should always remain separate twins, do not HIP-only unify. A change to one should be mirrored to the other, and they must stay behaviorally identical. (compute widths, narrowing, NaN rules.)
- CPU buffers go through [`bt_aligned_alloc`](Helpers/Alloc.h) — raw `aligned_alloc` is banned, and auto-enforced by [`Verifications/aligned_alloc_banned.sh`](Verifications/aligned_alloc_banned.sh)
- Fixed-width types, complying with _t ruling everywhere. This means `float32_t`, `float64_t`, `int32_t`, `uint32_t` and the rest of the alias family are what get used. Bare `float`, `double`, `unsigned ...`, and `char` based data types are prohibited beyond [`Tensor/DTypes.h`](Tensor/DTypes.h), where the alias is generated.
- No `long double` or the introduction of an alias for it anywhere, without a perfect and documented reason.
- The build rejects implicit float-to-double promotion. Do not disable that. (`-Werror=double-promotion`).

### Comment rules
Doxygen is used in this project. *Your functions should have Doxygen comments*

Here is a example file Doxygen comment, it goes at the top of all new files.
```cpp
/**
 * @file example.h
 * @author You?
 * @brief Brief summary.
 * @internal
 * Things that absolutely need to be said for the next maintainer.
 * @endinternal
 * @version 0.1
 * @date 2026-12-03
 */
```

*@file*: the file's exact name.
*@author*: The CREATOR of the file, not the person who last edited. If you added a file, put yourself, but don't touch pre-existing.
*@brief*: One or two sentences about what this is for.
*@internal..@endinternal*: For internal documentation. Each @ should be on its own line, like the example.
*@date*: The date of the last EDIT. You bump this up if you edit the file.


### Special Note, for versioning of files.
*@version*: The format is `MAJOR.MINOR.PATCH`, where patch is optional and files start at `0.1`. You bump always, if you adjust anything in the file. Here's how:

`MAJOR`: Contract changing, massive function additions/deletion, entry points moved or renamed for the API, caller behavior has been modified. Major going up resets minor and patch back to zero.

`MINOR`: Additive or behavior-modifying, like a new function/kernel/backend path, new dtype support, or a fix that changes outputs, like numerical fixes. If the API is unmodified, only appended to, it's minor. Minor going up resets patch back to zero.

`PATCH`: No behavior has changed. Refactors, portability, performance, or anything like that. If you aren't sure, it's probably a patch.

*Remember, version is for that file, not the project. A file could be beyond the public release, or behind.*

## Style rules
- Braces on all statements. No `if (x) foo();`.
- Use `if-init-statements` when the condition depends on a computed value, it shouldn't be scoped above the if. Memory optimization matters.
- Locals initialized from a bare numeric literal must use a typed alias, `auto total = float64_t{0.0};` instead of `auto x = 0.0`.
- CPU feature checks go through `IncludedCPUFeatures()`.
- GPU conversion kernels must match the CPU dispatcher's clamp/flag semantics fully. Divergence is a bug.
- Public headers under `Module/`, `Random/`, `Data/`, `Metrics/`, and `Serialization/` must stay bindable to Python, enforced in [`Verifications/bind_clean_public_api.sh`](Verifications/bind_clean_public_api.sh).
  - No non-const references to fundamental / fixed width alias types, or `std::optional`. No mutable pointer parameters or function pointers, and no C-style `...` parameters.
  - Deliberate exceptions get wrapped. Refer to examples:
    - `Module::named_parameters()`'s `Tensor*` pairs.
    - `BatchNorm::running_stats()`'s const pair,
    - `DataLoader::Iterator`'s dereference (where bindings use `next_batch()`).
- Never call `sync()` inside a pool worker, it will deadlock. Blocking waits belong on user threads.
- If you claim a size/layout/ABI fact, Verify it (compile + offsetof/static_assert).

## Pull requests
- One topic per PR. Do not create a "mega PR" where you merge other pending PRs into a massive request, or solve multiple unrelated bugs together.
- Follow the template.
- Sign your commits, in full, with an SSH key. A PR which had multiple commits before the merge should have every commit signed. Unsigned commits cannot be used.

## Issues
- Please look for your issue in the reported issues. If it's there, don't open a new one, comment on that.
- One major issue per PR, when possible. "X, which causes Y, Z" is fine, but "X, Y, Z" is not when they have no relation.
- Follow the template.
- Security problems go through the Security tab, never a public issue, see [SECURITY.md](SECURITY.md).
