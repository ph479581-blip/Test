# H3 Studio

Interface própria, sem ComfyUI, para o MiniMax-H3. Servidor em Python puro + uma página web.

## Rodar

```
# 1) testar a interface sem GPU (gera vídeos de teste)
H3_ENGINE=demo python server.py

# 2) com o modelo de verdade
pip install -r requirements.txt
python server.py
```

Abra http://127.0.0.1:7860

No Windows (PowerShell): `$env:H3_ENGINE="demo"; python server.py`

## Variáveis de ambiente

| Variável | Padrão | Para quê |
|---|---|---|
| `H3_ENGINE` | `auto` | `demo`, `h3` ou `auto` (usa o H3 se achar torch com CUDA) |
| `H3_REPO` | `MiniMaxAI/MiniMax-H3` | repo do Hugging Face; pode ser um derivado quantizado int8/fp8 |
| `H3_OFFLOAD` | `group` | `group` (GPU menor), `auto` ou `none` |
| `H3_PORT` | `7860` | porta |
| `H3_TOKEN` | vazio | se definido, só entra quem abrir o link com `?token=...` (use com túnel público) |

## Modos

- **Texto → Vídeo** (t2va)
- **Imagem → Vídeo** (fl2va): primeiro quadro e/ou último quadro
- **Referências** (ref2va): imagens, vídeo e áudio, a ordem importa
- **Imagem**: só no modo demo por enquanto (falta ligar o MiniMax-H3-Image)

## O que ainda não foi testado com o modelo real

O motor do H3 (`engine.py`) foi escrito a partir da documentação do diffusers, mas não rodou
numa GPU ainda. Os pontos mais prováveis de precisar de ajuste:

- carregar um repo quantizado (alguns exigem passos extras com torchao)
- o nome do componente do ref2va no offload por grupo (`transformer_ref`)
- LoRA: a documentação não traz o código de carregamento, então ainda não está na interface
- barra de progresso: o pipeline não informa o passo atual, a barra mostra só o tempo decorrido

## Licença do modelo

Os pesos abertos do MiniMax-H3 têm licença territorial. Leia a licença antes de usar.

## Arquivos

- `server.py`: servidor, fila de jobs, histórico
- `engine.py`: motor demo e motor H3
- `static/index.html`: a interface
- `outputs/`: vídeos gerados e `history.json`
- `uploads/`: imagens/vídeos/áudios enviados
