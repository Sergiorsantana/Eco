# Eco

Legendas ao vivo, interpretação e notas de reunião para qualquer chamada ou transmissão. Em Python, com qualquer serviço compatível com a API da OpenAI (OpenRouter, OpenAI, Ling, ZenMux ou um servidor na sua rede).

Inspirado nas funções do app de código aberto [Cicada](https://github.com/wquguru/cicada). É uma implementação original, não uma cópia do código dele.

## Demonstração

![Eco em funcionamento](docs/demo.gif)

[Vídeo em MP4 (48 s)](docs/demo.mp4). O vídeo mostra a reunião de exemplo: legendas com tradução, notas ao vivo, o clique numa nota que destaca a fala de origem, o histórico, a exportação e as configurações do serviço de IA.

> Sem chave de IA, a reunião de exemplo usa traduções e notas já escritas (`eco/demo.py`), para mostrar como fica o resultado. Com uma chave, a tradução e as notas vêm do serviço configurado.

## O que faz

| Função | Como funciona |
|---|---|
| **Legendas ao vivo** | Ouve um dispositivo de áudio (microfone ou *loopback* do sistema), separa as falas por energia (VAD), transcreve e mostra a tradução logo abaixo de cada linha. |
| **Tradução com contexto** | Envia as últimas linhas e um glossário ao modelo, para manter nomes e termos sempre com a mesma grafia. |
| **Notas ao vivo** | A cada *N* linhas, o LLM gera um JSON com resumo, tópicos, decisões, tarefas (com responsável) e um *fishbone* de causas. Cada item cita os ids das linhas de origem; clique num item para ver a fala. |
| **Interpretação** | Segure o **Alt direito (⌥)** e fale. Sua fala é transcrita, traduzida, sintetizada (TTS) e tocada num microfone virtual (BlackHole, VB-Cable ou *null sink*), que você escolhe como microfone no Zoom, Meet ou Teams. |
| **Importar gravação** | Aceita qualquer áudio ou vídeo (decodificado pelo ffmpeg). Passa pelo mesmo pipeline e gera notas. |
| **Exportar** | Markdown, SRT bilíngue e Word (.docx). |
| **Privacidade** | A chave fica em `~/.eco/config.json` (modo 600). O servidor escuta só em `127.0.0.1`. Não há telemetria. |

## Arquitetura

```
áudio (dispositivo | arquivo | demo)
   │  chunks float32 16 kHz
   ▼
Segmenter (VAD por energia, piso de ruído adaptativo, corte máx. 12 s)
   │  Utterance(audio, start, end)
   ▼
ASR ──► linha emitida  ──► Translator (contexto + glossário) ──► tradução emitida
                                   │ a cada N linhas (tarefa em segundo plano, sem bloquear)
                                   ▼
                             write_notes → JSON validado → evento "notes"
   eventos ─► WebSocket (navegador)  |  terminal (CLI)  |  Session.save() → ~/.eco/sessions/*.json
```

Arquivos em `eco/`: `segmenter.py` (VAD), `providers.py` (ASR, chat e TTS compatíveis com a OpenAI, faster-whisper local e versões *fake* offline), `pipeline.py` (orquestração assíncrona), `translate.py`, `notes.py`, `interpret.py`, `export.py`, `audio.py`, `server.py` (FastAPI + WebSocket), `web/index.html`, `cli.py`.

## Instalação

```bash
pip install -e ".[audio,docx,hotkey]"
```

Para reconhecimento de voz no próprio computador, sem enviar áudio:

```bash
pip install -e ".[local]"
```

No Linux, a captura de áudio precisa do PortAudio:

```bash
sudo apt install libportaudio2 ffmpeg
```

Configure a chave:

```bash
eco config base_url=https://openrouter.ai/api/v1 api_key=sk-... chat_model=openai/gpt-4o-mini target_language=Portuguese
```

Sem chave, tudo roda em **modo de pré-visualização offline**, com reconhecimento e tradução de mentira. É útil para testar a interface.

## Uso

```bash
eco serve
```

```bash
eco demo
```

```bash
eco devices
```

```bash
eco live --device "Monitor of"
```

```bash
eco import reuniao.mp4
```

```bash
eco interpret --out "BlackHole"
```

```bash
eco sessions
```

```bash
eco export 20261127 -f srt
```

- `eco serve` abre o app web em http://127.0.0.1:8765.
- `eco demo` roda a reunião de exemplo no terminal.
- `eco devices` lista os dispositivos. Os marcados com "← system audio" são *loopback*.
- `eco live --device …` legenda o áudio do sistema no terminal.
- `eco import …` transcreve, traduz e resume uma gravação.
- `eco interpret --out …` faz interpretação com o Alt direito e toca o resultado no microfone virtual.
- `eco sessions` e `eco export` listam e exportam reuniões salvas.

### Como ouvir o áudio do sistema

- **macOS**: instale o BlackHole 2ch e crie um *Multi-Output Device* (alto-falantes + BlackHole) no Audio MIDI Setup.
- **Windows**: ative o "Stereo Mix" ou instale o VB-Cable e use "CABLE Output".
- **Linux**: use a fonte "Monitor of …" dos alto-falantes (PulseAudio ou PipeWire).

### Cada etapa num servidor diferente

`asr_base_url` e `tts_base_url` apontam reconhecimento e voz para outras máquinas. Por exemplo, um faster-whisper-server na sua rede local, que não precisa de chave.

## Testes

```bash
pip install -e ".[dev,docx]"
```

```bash
pytest
```

São 15 testes: VAD, tradução com contexto, notas (incluindo o descarte de ids de linha inventados), o pipeline completo com a demo, falha do ASR, exportação MD/SRT/DOCX, persistência, interpretação, o formato das requisições HTTP contra um serviço *mock* e o fluxo completo do app web via WebSocket.

## Licença

Apache-2.0
