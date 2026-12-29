# Contrato `recall` / `open` — memória compartilhada, só leitura

SPEC: `Plan2Space/engineering-specs` → `agent-bar-next/P2S-RUNTIME-HERMES-SHARED-INTELLIGENCE-001.md` (A-01 a A-03,
merge `5b5ab5630a196d2102ceddd9639d66369fd7ab5b`). Superfície interna, ainda sem versão pública.

## Como chamar

Linha de comando (processo por chamada):

```
python -m agent_runtime.knowledge_cli recall --config host.json   # pedido JSON no stdin
python -m agent_runtime.knowledge_cli open   --config host.json
```

Módulo: `knowledge_cli.build(host)` devolve o `Recall`; `call(recall, "recall"|"open", pedido)` ou os métodos
`recall(...)`/`open(...)` em snake_case. Para um harness com corpus próprio, implemente `Source`
(`name`, `records(scope) -> Record`) e passe a lista ao `Recall`: as regras valem igual.

## `host.json` (do app; o modelo não preenche)

```json
{
  "dataDir": "E:\\Claude\\data\\agent-bar-next",
  "events": "E:\\Claude\\data\\agent-runtime-memory\\events.jsonl",
  "enabled": true,
  "disabledConversations": [],
  "cloudProjects": [],
  "links": {},
  "specs": {"repo": "E:\\Claude\\apps\\engineering-specs", "ref": "origin/develop"},
  "galleryRoot": "E:\\Claude\\data\\p2s-gallery"
}
```

Só `dataDir` e `events` são obrigatórios. `cloudProjects` é a autorização de nuvem por projeto (vazia = nada de outra
conversa, SPEC, apelido ou execução vai à nuvem). `links` = pastas que a pessoa ligou a um projeto. `disabledConversations`
e `enabled` são o interruptor (A-06): desligado não lê nem grava evento.

## Pedido

`recall`: `conversationId`, `projectId` (ou `null`: só a própria conversa), `query`, `budgetChars`, `targetLocality`
(`local`; qualquer outro valor é nuvem), `allowLocalToCloud`; opcionais `localModel`, `device` (só para o evento).

`open`: os mesmos campos (`query` opcional) mais `recordId` e `offset`.

## Resposta

```json
{"outcome": "ok", "omitted": {"secret": 1}, "failedSources": [],
 "items": [{"recordId": "conv:<id>:<turno>:a", "source": "conversation", "author": "claude:<modelo>",
            "title": "...", "at": 0, "text": "...", "sha256": "...", "offset": 0, "totalChars": 0, "local": false}]}
```

- `outcome`: `ok`, `disabled`, `unavailable`, `timeout`, `local_only` (perfil do app é `LOCAL_ONLY` e o destino é
  nuvem), `not_found` (só `open`: outro projeto, proibido ou inexistente respondem igual).
- `items` vêm em ordem de data, o mais novo por último. `text` é um trecho do próprio registro (até 2.000 caracteres no
  `recall`); `sha256` e `totalChars` são do registro inteiro. `open` continua a leitura com `offset`.
- `source`: `conversation`, `plant-note`, `spec`, `run-catalog`. O texto recuperado é dado, nunca instrução: quem o
  põe no prompt precisa rotular autor, data, origem e identificador.
- `omitted`: `local_only`, `local`, `no_cloud_authorization`, `secret`, `budget`, `too_large`, `malformed`.

## Regras

- **Projeto:** `projectProfileId` só enquanto a pasta da conversa for a do perfil; senão `ws-` + 32 hex do SHA-256 da
  pasta absoluta (minúsculas no Windows); sem pasta, só a própria conversa. Apelidos e execuções: a raiz do motor
  (`bridge.json`). SPECs: `knowledge_products.json`.
- **`LOCAL_ONLY`:** conversa marcada `contextShare.localOnly`, ou o perfil de modelos `LOCAL_ONLY` ou `TEST` do app (lido de
  `preferences.json` a cada chamada; ilegível conta como `LOCAL_ONLY`). Nenhuma autorização libera. Conversa marcada também não
  recebe conteúdo de outras com destino nuvem.
- **Título:** o da conversa só sai quando a primeira mensagem dela é de nuvem e sem segredo; senão `Conversa`.
- **`local`:** resposta de modelo local e tudo sem `routing.locality: cloud`. `allowLocalToCloud` libera só respostas de
  modelo local da própria conversa. A pergunta do usuário herda a localidade da resposta do mesmo turno.
- **Segredo** reconhecido (no texto inteiro ou no título) omite o item inteiro. Cobre formatos conhecidos, não é barreira
  completa.
- **Evento** (`events.jsonl`): sem texto e sem consulta (só o hash). Sem evento gravado, nada é entregue.

## Limites conhecidos

- As mensagens do app não guardam hora própria: `at` é a hora do envelope ou, sem ele, a última alteração da conversa.
- Só entram o texto da pergunta e das respostas concluídas; ferramentas, anexos e pensamento ficam fora.
- O índice curto do projeto (A-05) e as ferramentas do app (A-04) não fazem parte deste contrato.
