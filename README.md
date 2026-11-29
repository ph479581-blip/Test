# H3 Studio

Interface independente, calma e sem nós para geração de imagens e vídeos com **MiniMax-H3** e **10Eros Max 8stepTurbo (int8 HQ)**, sem ComfyUI.

## Estrutura do repositório

- `src/`, `index.html`, `server.ts`: interface web React + servidor de desenvolvimento/ponte em Node.
- `python/server.py`, `python/engine.py`, `python/requirements.txt`: motor Python puro (`diffusers` + `ModularPipeline`) com suporte a checkpoints `.safetensors` únicos (`H3_TRANSFORMER_FILE`) e offload para GPUs menores.
- `notebooks/H3_Studio_Kaggle_Colab.ipynb`: notebook pronto para clonar este repositório no **Kaggle** ou **Google Colab** com GPU.

## Como rodar no Kaggle (com GPU)

1. Suba este projeto para um repositório no GitHub.
2. Importe `notebooks/H3_Studio_Kaggle_Colab.ipynb` no Kaggle.
3. Ative **Internet: ON** e selecione a GPU em **Accelerator** (se usar repositório privado no Hugging Face, adicione `HF_TOKEN` em **Add-ons → Secrets**).
4. Na Célula 1, preencha `GITHUB_REPO` com a URL do seu repositório e execute as células **1 → 2 → 3 → 4 → 5** no modo interativo.
5. Abra o link `trycloudflare.com/?token=...` exibido na última célula.

## Como rodar localmente

### Modo interface + demonstração (Node + FFmpeg)
```bash
npm install --legacy-peer-deps
npm run dev
```
Acesse `http://127.0.0.1:3000`.

### Modo GPU local (Python)
```bash
npm install --legacy-peer-deps && npm run build
pip install -r python/requirements.txt
python python/server.py
```
Acesse `http://127.0.0.1:7860`.
