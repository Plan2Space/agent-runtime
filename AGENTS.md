# AGENTS.md — agent-runtime

Instruções para qualquer agente de código (Claude Code, outros).
O Codex foi aposentado em 2026-12-11 ([ADR 0005](docs/adr/0005-codex-retired.md)); seus fatos antigos
continuam legíveis.

**Regras deste repositório:** [CLAUDE.md](CLAUDE.md). Elas valem para qualquer agente, não só para o Claude.

Regras comuns do Plan2Space, iguais para todo agente de código, numa fonte só (não copiadas aqui):

- **Papéis, worktree, risco e `APROVADO <RISCO> <sha40>`, Board, Frente `CODEX` (aposentada em 2026-12-11),
  dono da tarefa pelos fatos do agent-runtime:** `Plan2Space/engineering-specs` → `plan2space/P2S-SESSION-OPERATING-MODEL.md` §12
  (sempre pelo SHA do `main` do engineering-specs).
- **SPECs:** `Plan2Space/engineering-specs`, mapa `<produto>/README.md`, sempre por SHA.
- **Skills e contrato de ownership:** `Plan2Space/claude-engineering-skills` (`catalog/skills.json`,
  `contracts/ownership.v2.md`), por SHA da release.
- **Estado:** Issues e [Project #1](https://github.com/orgs/Plan2Space/projects/1).

Regra nova que valha para os dois agentes entra numa dessas fontes, nunca neste arquivo.
