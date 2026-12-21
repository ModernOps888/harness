# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| `1.0.x` (`master`) | Yes |
| `< 1.0.0` | No |

## Reporting a Vulnerability

Please **do not** open public GitHub issues for suspected security vulnerabilities.

Use **GitHub Private Vulnerability Reporting** to submit a confidential report directly to the maintainer:

- **Private Advisory Submission**: https://github.com/ModernOps888/harness/security/advisories/new

Include reproduction steps, affected component (`crates/harness-server`, `crates/harness-cli`, `vscode-extension`, or workspace MCP tools), and impact scope. Reports are acknowledged within 72 hours.

## Security Boundaries & Operational Assumptions

- **Loopback-Bound Local Proxy**: `harness-server` (`127.0.0.1:8090`) and upstream `llama-server` (`127.0.0.1:8089`) are designed for single-user local loopback operation on a developer workstation. Do not expose `:8089` or `:8090` directly to untrusted networks without TLS and an authenticating reverse proxy.
- **Workspace Root Confinement**: Local filesystem and tool integrations must remain jailed to the configured workspace directory. Any path traversal or confinement bypass outside the configured workspace root is treated as an in-scope security defect.
- **Model Weights & Prompts**: Quantized `.gguf` weights and third-party model outputs should be treated as untrusted inputs; verify SHA-256 digests when downloading model weights from external hubs.
