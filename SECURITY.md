# Security and local data

Run the APIs on loopback in a trusted environment. They assume a single local researcher with access to projects, files and optional provider credentials. Treat project files, DuckDB views, SQLite files, evaluator endpoints and user-supplied provider URLs as trusted inputs. Review any remote endpoint before sending it data or credentials.

Keep credentials, provider payloads, personal ledgers and licensed datasets out of Git. If a secret is exposed, revoke it at the provider. For a vulnerability use GitHub private vulnerability reporting on the affected repository. Share only a minimal reproduction with synthetic inputs.
