# Security Policy

## Supported versions
Currently, the head of all branches is supported for a report, as release count doesn't easily allow for targeted versions.

## Reporting

Use GitHub private vulnerability reporting (Security tab → Report a
vulnerability). Don't open public issues for security problems.

Expect acknowledgment within 7 days, as well as an action plan. No bounty, but credit in the fix
commit if you desire.

## Scope

Security issues are unlikely to be a significant issue in this repository given what it is. Examples of a possible security issue could be:

- Privilege Escalation 
- Serialization Issues allowing for malformed input which can risk the user.
- Memory allocation faults allowing for out of bounds R/W.
- Unsafe `.bt` loading allowing of injections, such as introducing malicious files or crashing the users device.