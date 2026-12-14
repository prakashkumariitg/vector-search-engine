# 1. C++20, CMake and GoogleTest; a library first

Date: 14 Dec 2026 · Status: accepted

## Context

This repo is the C++ HNSW vector search engine (project B). It started early, on 14 Dec 2026, because the ledger
and the AI agent were ahead of schedule. It must not change either of them. The AI agent reaches its vector store
only through its `VectorIndex` interface, so this engine can replace pgvector there later, behind a small service.

## Decision

- **C++20** (`std::span`, concepts), **CMake**, **GoogleTest** fetched at configure time.
- Warnings as errors (`-Wall -Wextra -Wpedantic -Wconversion -Wshadow`, `/W4` on MSVC).
- CI on three toolchains: GCC Release, Clang Debug with AddressSanitizer + UBSan, MSVC Release.
- A **library first**, with no server. A network API comes only when the agent integration needs it.

## Consequences

- Sanitizers catch memory bugs in the graph code early, where they are hardest to find by hand.
- Configuring the first time needs network access to download GoogleTest (with git, which works where the MinGW CMake has no TLS certificates).
