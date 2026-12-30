# Sinal das sessões do Claude Code

Cada sessão grava, só neste computador, se está trabalhando, esperando você ou parada. Usa o contrato
`session_heartbeat/1.0` e o esquema do EventStore, num arquivo próprio: `%USERPROFILE%\.p2s\session-hook\heartbeats.sqlite`.

**Grava:** id encurtado da sessão, estado, horário e nome do modelo.
**Não grava:** pedido, resposta, entrada ou saída de ferramenta, pasta, transcrição, mensagem de erro, credencial.
Nada é enviado para fora.

## Ligar, desligar, conferir

```powershell
python scripts/claude_sessions.py install
```

```powershell
python scripts/claude_sessions.py remove
```

```powershell
python scripts/claude_sessions.py status
```

`install` e `remove` copiam antes o `settings.json` para `settings.json.bak-p2s-<data>`. `remove` tira só os hooks deste
sinal. Sessões já abertas podem precisar ser reabertas para pegar a mudança.

## Por que não atrapalha

Os hooks são `async` (o Claude Code não espera), menos `Interrupt` e `SessionEnd`, que levam uma fração de segundo. O programa sempre sai com 0, não escreve nada na saída e desiste em
1 s se o arquivo estiver ocupado. Batimentos com mais de 48 h são apagados quando uma sessão começa.

## Limites

- Os hooks `async` podem terminar fora de ordem; o estado se corrige no batimento seguinte.
- Sessão encerrada à força fica no último estado até o leitor considerá-la velha.
- Qualquer processo deste usuário que escreva no arquivo pode forjar uma sessão.
- Depois que você autoriza uma ferramenta demorada, o estado continua "esperando você" até ela terminar.
- `Interrupt` existe a partir do Claude Code 2.1.335; versões anteriores avisam que ignoraram o evento.
- Sessão encerrada sai do arquivo na hora.
- Precisa de Python 3.11 ou mais novo.
- Só Claude Code.
