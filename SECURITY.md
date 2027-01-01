# Security Policy

## Reporting a vulnerability

If you find a security issue in Kyojin (such as arbitrary file access, request smuggling, sandbox escape in tooling, or unsafe deserialization when loading model packs), please avoid posting exploit details in a public issue before a fix is ready.

Report it via GitHub's private vulnerability reporting on this repository, or email `contact@yamzlabs.com` with reproduction steps and affected versions.

## Deployment note

Kyojin binds to `127.0.0.1` by default and does not enforce authentication. Do not expose `--host 0.0.0.0` to untrusted networks without placing an authenticating reverse proxy in front.
